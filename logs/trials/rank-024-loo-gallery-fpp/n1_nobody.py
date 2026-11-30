"""rank-024 n1: make the "nobody" share of direction A informative (validation gallery, CALIB only).

Direction A's game evidence is  e[t] = p_none + sum_g p_g * rho[c, t, level_g].  On average 0.7 of the mass is
p_none (the opponent is not recognised), and that share says nothing about the target's level.
But the opponent's side still shows roughly how strong he is. A level probe on the style embedding gives
q(b | side), and with the pairing table the unrecognised share becomes

    p_none * S[t],   S[t] = sum_b rho[c, t, b] w_b / sum_b w_b,   w_b = P(b | c) * (q_b / prior_b) ** tau

(tau = 0 gives S = 1, i.e. today's formula). The probe is a multinomial logistic regression on the encoders'
HELD-OUT own sides of gallery players (labels of gallery players only). tau is the one number chosen here, by the
calib cross-entropy of stack + A (player halves: chosen on one half, reported on the other).

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2d IDPIPE_FIT=e2d python n1_nobody.py [save]
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import idpipe as ip  # noqa: E402

R = 8
TAUS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
torch.manual_seed(0)


def embed(X, kind, gids):
    """Unit embeddings of every member, concatenated: [len(gids), 256 * members]."""
    o = np.argsort(gids)
    out = []
    for run in X.runs:
        m = np.load(os.path.join(run, 'emb_train_%s.npy' % kind), mmap_mode='r')
        e = np.empty((len(gids), m.shape[1]), np.float32)
        e[o] = np.asarray(m[gids[o]], np.float32)
        out.append(ip.unit(e))
    return np.concatenate(out, 1)


def fit_probe(E, y, wd=1e-3, steps=300):
    Et, yt = torch.as_tensor(E, dtype=torch.float64), torch.as_tensor(y)
    W = torch.zeros(E.shape[1], 10, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=steps, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Et @ W + b, yt) + wd * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def probe(E, Wb):
    lg = E.astype(np.float64) @ Wb[0] + Wb[1]
    lg -= np.logaddexp.reduce(lg, 1, keepdims=True)
    return np.exp(lg)


def report(name, q, y, prior):
    top = q.argmax(1)
    print('  %-46s top-1 %.3f | within one level %.3f | CE %.4f (prior alone %.4f) | mean |error| %.2f levels' % (
        name, (top == y).mean(), (np.abs(top - y) <= 1).mean(), -np.log(q[np.arange(len(y)), y]).mean(),
        -np.log(prior[y]).mean(), np.abs((q * np.arange(10)).sum(1) - y).mean()), flush=True)


def main():
    X = ip.Ctx('val')
    X.classes()
    P, PB = ip._load_params()
    rho = P['rho']
    # ---- probe: held-out own sides of gallery players (the encoders never trained on these games)
    vg = np.sort(X.val_gids())
    ip.guard(X.gal_player[X.pid[vg]].all(), 'n1: the probe is trained on gallery players only')
    Ev, yv = embed(X, 'own', vg), X.y[vg]
    prior = np.bincount(yv, minlength=10) / len(yv)
    half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[vg]]
    Wh = fit_probe(Ev[half], yv[half])
    print('level probe on %d held-out own sides (%d-d), wd 1e-3' % (len(vg), Ev.shape[1]))
    report('seen players, other half of the players', probe(Ev[~half], Wh), yv[~half], prior)
    Wb = fit_probe(Ev, yv)
    lab = X.load('idc_lab_calib.npz')
    lab['idx'], lab['val'] = lab['idx'][:, :ip.TOPM], lab['val'][:, :ip.TOPM]
    X.guard_lab(lab, 'idc_lab_calib (as read by n1)', False)
    rows = lab['rows']
    report('calib players (never seen), own sides', probe(embed(X, 'own', rows), Wb), X.y[rows], prior)     # calib labels: evaluation only
    q = probe(embed(X, 'opp', rows), Wb)                                 # the anonymous opponent's side: no label exists
    r = q / prior[None, :]
    # ---- P(opponent level | condition) from the soft identifications of the gallery games (as rank-020 fitted rho)
    labB = X.load('ens_lab_poolB.npz')
    pB, _ = ip.lab_probs(labB['idx'][:, :ip.TOPM], labB['val'][:, :ip.TOPM], PB['a'], PB['c0'])
    Pbc = np.full((4, 10), 0.5)
    np.add.at(Pbc, (np.repeat(X.cond[labB['rows']], pB.shape[1]), X.plevel[labB['idx'][:, :ip.TOPM]].ravel()), pB.ravel())
    Pbc /= Pbc.sum(1, keepdims=True)
    S0 = np.einsum('ctb,cb->ct', rho, Pbc)
    print('check: sum_b rho[c, t, b] P(b | c) should be 1: min %.3f max %.3f (conditions 0-2)' % (S0[:3].min(), S0[:3].max()))
    p, pn = ip.lab_probs(lab['idx'], lab['val'], P['a'], P['c0'])
    c, lev = X.cond[rows], X.plevel[lab['idx']]
    known = np.stack([(p * rho.ravel()[c[:, None] * 100 + lev + 10 * t]).sum(1) for t in range(10)], 1)     # [n, 10]

    def game_ev(tau, only_probe=False):
        w = Pbc[c] * r ** tau
        w /= w.sum(1, keepdims=True)
        S = np.einsum('ntb,nb->nt', rho[c], w) / S0[c]
        return np.log(S) if only_probe else np.log(known + pn[:, None] * S)

    d = X.draws('calib', R)
    stc = np.load(os.path.join(ip.OUT, 'stack_dev2calib.npz'))['logp'][:R]
    stc = stc - np.logaddexp.reduce(stc, -1, keepdims=True)
    gidx = np.full(X.N, -1)
    gidx[rows] = np.arange(len(rows))
    pos = gidx[d['gids']]
    assert (pos >= 0).all()

    def to_q(gl):
        lp = gl[pos]
        out = np.empty((R, d['n'].shape[1], 10))
        for k in range(R):
            g0, g1 = d['goff'][k], d['goff'][k + 1]
            out[k] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][k])[:-1]]), axis=0)
        return out

    labq, pidq = d['label'], d['pid']
    ph = (np.random.default_rng(1).random(int(pidq.max()) + 1) < 0.5)[pidq] if np.issubdtype(pidq.dtype, np.integer) else None
    if ph is None:
        u, inv = np.unique(pidq, return_inverse=True)
        ph = (np.random.default_rng(1).random(len(u)) < 0.5)[inv.reshape(pidq.shape)]

    def ce(lp, m=None):
        lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
        v = -np.take_along_axis(lp, labq[..., None], -1)[..., 0]
        return float(v.mean() if m is None else v[m].mean())

    def score(lp, m=None):
        s = np.stack([ek.per_question_score(ek.decode_expscore(lp[k]), labq[k]) for k in range(R)])
        return float(s.mean() if m is None else s[m].mean())

    print('calib, draws 0-%d: stack alone CE %.4f score %.4f' % (R - 1, ce(stc), score(stc)))
    res = {}
    for tau in TAUS:
        LLa, LLp = to_q(game_ev(tau)), to_q(game_ev(tau, True))
        res[tau] = (ce(stc + LLa, ph), ce(stc + LLa, ~ph), LLa)
        print('  tau %.2f: stack x A CE %.4f score %.4f | halves CE %.4f / %.4f | stack x probe only (no identity) CE %.4f score %.4f' % (
            tau, ce(stc + LLa), score(stc + LLa), res[tau][0], res[tau][1], ce(stc + LLp), score(stc + LLp)), flush=True)
    ta = min(TAUS, key=lambda t: res[t][0])
    tb = min(TAUS, key=lambda t: res[t][1])
    print('tau chosen on half 1: %.2f -> half 2 CE %.4f (tau 0: %.4f) | chosen on half 2: %.2f -> half 1 CE %.4f (tau 0: %.4f)' % (
        ta, res[ta][1], res[0.0][1], tb, res[tb][0], res[0.0][0]))
    tall = min(TAUS, key=lambda t: res[t][0] + res[t][1])
    print('tau on all of calib: %.2f' % tall)
    if 'save' in sys.argv[1:]:
        z = X.load('LL_calib.npz')
        np.savez(os.path.join(X.dir, 'LL_calib%s_n1.npz' % ip.TAG), LLa=res[tall][2], LLb=z['LLb'])
        json.dump(dict(tau=tall, wd=1e-3, runs=[os.path.basename(x) for x in X.runs]), open(os.path.join(HERE, 'n1%s_params.json' % ip.TAG), 'w'))


if __name__ == '__main__':
    main()
