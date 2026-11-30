"""rank-024 l2: personal pairing profiles from CONFIDENT recognitions, both directions (validation gallery, CALIB only).

l1 showed that whom a gallery player G actually meets says more than G's level. Here the profile is built so that it
cannot contain the target's own games (the direction-B trap of section 17):

    N_G[c, m] = number of labelled players of level m that G is known to have played, from
        (own)   G's own file: opponent sides recognised as a labelled player with top p >= THR  -> that player's level
        (other) other gallery files: opponent sides recognised as G with top p >= THR           -> the file owner's level
    A side of an unlabelled player (a calib / dev / test player) is almost never recognised with confidence
    (measured below), so the target's own games do not enter.

    e[t] = p_none + sum_G p_G * rho[c, t, level_G] * (N_G[c', t] + kappa * pi0[c', level_G, t]) / ((n_G[c'] + kappa) * pi0[c', level_G, t])

pi0 = the average profile of G's level under the same counts; kappa -> infinity is today's formula.

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2dx IDPIPE_FIT=e2dx python l2_personal2.py [thr=0.8] [dirs=own,other]
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import idpipe as ip  # noqa: E402

R = 8
KAPPAS = (1e9, 100.0, 50.0, 30.0, 20.0, 10.0, 5.0)
FLIP = np.array([0, 2, 1, 3])
OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
THR = float(OPTS.get('thr', 0.8))
DIRS = OPTS.get('dirs', 'own,other').split(',')


def confident_pool(X, PB):
    """(rows, recognised player, p) of the pool-B opponent sides whose first candidate has p >= THR."""
    labB = X.load('ens_lab_poolB.npz')
    idx, val = labB['idx'][:, :ip.TOPM], labB['val'][:, :ip.TOPM]
    X.guard_lab(dict(rows=labB['rows'], idx=idx, val=val), 'ens_lab_poolB (as read by l2)', True)
    p, _ = ip.lab_probs(idx, val, PB['a'], PB['c0'])
    k = p[:, 0] >= THR
    return labB['rows'][k], idx[k, 0], p[k, 0], len(k)


def personal_counts(X, PB, dirs=DIRS):
    rows, who, p, total = confident_pool(X, PB)
    owner = X.pid[rows]
    ip.guard(X.gal_player[owner].all() and X.gal_player[who].all() and (owner != who).all(),
             '%s l2: counts come from gallery files and gallery players only, never a player against himself' % X.name)
    N = np.zeros((len(X.players), 4, 10))
    if 'own' in dirs:
        np.add.at(N, (owner, X.cond[rows], X.plevel[who]), p)
    if 'other' in dirs:
        np.add.at(N, (who, FLIP[X.cond[rows]], X.plevel[owner]), p)
    return N, len(rows), total


def reference(X, N, rho):
    """Average profile of every level under the same counts (a little of the level table mixed in for empty cells)."""
    Pm = N.sum(0) + 0.5
    Pm /= Pm.sum(1, keepdims=True)
    tab = rho * Pm[:, None, :]
    tab = tab / tab.sum(2, keepdims=True)
    emp = np.zeros((4, 10, 10))
    np.add.at(emp, (np.repeat(np.arange(4), len(X.players)), np.tile(X.plevel, 4)), N.transpose(1, 0, 2).reshape(-1, 10))
    return (emp + 5.0 * tab) / (emp.sum(2, keepdims=True) + 5.0)


def game_evidence(p, pn, idx, c, X, rho, N, pi0, kappa):
    cf = FLIP[c]
    lev_g = X.plevel[idx]
    base = np.stack([rho.ravel()[c[:, None] * 100 + lev_g + 10 * t] for t in range(10)], 2)        # rho[c, t, lev_g]
    Ng, ng, p0 = N[idx, cf[:, None]], N[idx, cf[:, None]].sum(2), pi0[cf[:, None], lev_g]
    r = (Ng + kappa * p0) / ((ng[..., None] + kappa) * p0)
    return np.log(pn[:, None] + (p[..., None] * base * r).sum(1))


def precision_check(X, PB):
    """How often is a side with top p >= THR right, and how often does a side of a player OUTSIDE the gallery pass?
    On the encoders' held-out own sides, with the pool-B recipe (encoder + beta * NB, top 12, rank-020's softmax)."""
    rows, idx, nn, nbs, pos, cover = ip._val_pair(X)
    beta = ip.fit_get('beta')['beta']
    sc = nn + beta * nbs
    for name, mask_truth in (('true player in the gallery', False), ('true player removed', True)):
        s = sc.copy()
        if mask_truth:
            s[np.arange(len(s))[cover], pos[cover]] = -np.inf
        o = np.argsort(-s, axis=1)[:, :ip.TOPM]
        pp, _ = ip.lab_probs(np.take_along_axis(idx, o, 1), np.take_along_axis(s, o, 1), PB['a'], PB['c0'])
        k = pp[:, 0] >= THR
        right = cover & (o[:, 0] == pos)
        print('  held-out own sides, %-28s: top p >= %.2f on %.3f of the sides%s' % (
            name, THR, k.mean(), '' if mask_truth else ' (right: %.3f)' % right[k].mean()))


def main():
    X = ip.Ctx('val')
    X.need_run()
    X.classes()
    P, PB = ip._load_params()
    rho = P['rho']
    precision_check(X, PB)
    N, nconf, total = personal_counts(X, PB)
    n = N.sum((1, 2))
    gal = X.gal_player
    print('confident opponent sides: %d of %d (%.3f) | directions %s | known labelled opponents per gallery player: median %.1f, quartiles %.1f / %.1f, none: %.3f' % (
        nconf, total, nconf / total, DIRS, np.median(n[gal]), *np.percentile(n[gal], [25, 75]), (n[gal] == 0).mean()))
    pi0 = reference(X, N, rho)
    lab = X.load('idc_lab_calib.npz')
    idx, val = lab['idx'][:, :ip.TOPM], lab['val'][:, :ip.TOPM]
    X.guard_lab(dict(rows=lab['rows'], idx=idx, val=val), 'idc_lab_calib (as read by l2)', False)
    rows = lab['rows']
    p, pn = ip.lab_probs(idx, val, P['a'], P['c0'])
    c = X.cond[rows]
    d = X.draws('calib', R)
    stc = np.load(os.path.join(ip.OUT, 'stack_dev2calib.npz'))['logp'][:R]
    stc = stc - np.logaddexp.reduce(stc, -1, keepdims=True)
    gidx = np.full(X.N, -1)
    gidx[rows] = np.arange(len(rows))
    pos = gidx[d['gids']]
    assert (pos >= 0).all()
    labq = d['label']
    u, inv = np.unique(d['pid'], return_inverse=True)
    ph = (np.random.default_rng(1).random(len(u)) < 0.5)[inv.reshape(d['pid'].shape)]

    def to_q(gl):
        lp = gl[pos]
        out = np.empty((R, d['n'].shape[1], 10))
        for k in range(R):
            g0, g1 = d['goff'][k], d['goff'][k + 1]
            out[k] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][k])[:-1]]), axis=0)
        return out

    def ce(lp, m=None):
        lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
        v = -np.take_along_axis(lp, labq[..., None], -1)[..., 0]
        return float(v.mean() if m is None else v[m].mean())

    def score(lp):
        return float(np.mean([ek.per_question_score(ek.decode_expscore(lp[k]), labq[k]).mean() for k in range(R)]))

    res = {}
    for kap in KAPPAS:
        LLa = to_q(game_evidence(p, pn, idx, c, X, rho, N, pi0, kap))
        res[kap] = (ce(stc + LLa, ph), ce(stc + LLa, ~ph))
        cur = ' / '.join('%.3f' % np.mean([ek.per_question_score(ek.decode_expscore((stc + LLa)[k]), labq[k])[d['n'][k] == q].mean() for k in range(R)]) for q in (5, 10, 15, 20))
        print('  kappa %-6g: stack x A CE %.4f score %.4f | halves %.4f / %.4f | n=5/10/15/20: %s' % (kap, ce(stc + LLa), score(stc + LLa), *res[kap], cur), flush=True)
    ka = min(KAPPAS, key=lambda k: res[k][0])
    kb = min(KAPPAS, key=lambda k: res[k][1])
    print('kappa chosen on half 1: %g -> half 2 CE %.4f (today %.4f) | chosen on half 2: %g -> half 1 CE %.4f (today %.4f)' % (
        ka, res[ka][1], res[1e9][1], kb, res[kb][0], res[1e9][0]))


if __name__ == '__main__':
    main()
