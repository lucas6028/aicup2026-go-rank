"""rank-024 k1: exemplar scores for direction A's identity model (validation gallery; identity only, no rank label).

The encoder scores a side against ONE row per class (the classifier row). A player is not one point: black and white
games, several opening families. Here every candidate also gets scores against his individual training games:

    max_i cos(q, x_i)      and      kde_k = log mean_i exp(k * (cos(q, x_i) - 1))   for k in KAPPAS

(x_i = the candidate's own sides the encoder trained on; q = the side to recognise; mean over the ensemble members).
The identity-calibration model (rank-020 s15) is refitted with these as extra candidate features on one half of the
players of the encoders' held-out games and reported on the other half, next to the model without them.

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2d IDPIPE_FIT=e2d python k1_exemplar.py
"""
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import idpipe as ip  # noqa: E402

KAPPAS = (8.0, 16.0, 32.0, 64.0)
NAMES = ['max'] + ['kde%d' % k for k in KAPPAS]
t0 = time.time()
say = lambda *a: print('[%5.0fs]' % (time.time() - t0), *a, flush=True)  # noqa: E731


class Exemplars:
    """Own sides of the encoders' training games, sorted by player, for every ensemble member."""

    def __init__(self, X):
        tr = np.load(os.path.join(X.run, 'train_gids.npy'))
        for run in X.runs[1:]:
            assert (np.load(os.path.join(run, 'train_gids.npy')) == tr).all(), 'members trained on different games'
        ip.guard(X.gal_player[X.pid[tr]].all(), '%s k1: exemplars are games of gallery players only (%d)' % (X.name, len(tr)))
        o = np.argsort(X.pid[tr], kind='stable')
        self.gid = tr[o]
        p = X.pid[self.gid]
        self.start = np.searchsorted(p, np.arange(len(X.players)))
        self.end = np.searchsorted(p, np.arange(len(X.players)), side='right')
        so = np.argsort(self.gid)
        self.E = []
        for run in X.runs:
            m = np.load(os.path.join(run, 'emb_train_own.npy'), mmap_mode='r')
            e = np.empty((len(tr), m.shape[1]), np.float32)
            e[so] = np.asarray(m[self.gid[so]], np.float32)
            self.E.append(ip.unit(e))
        say('exemplars: %d games of %d players, %d members' % (len(tr), (self.end > self.start).sum(), len(self.E)))

    def feats(self, Q, idx, valid, exclude_gid=None):
        """Q: list of [n, E] unit query embeddings (one per member); idx [n, M] candidate player ids. -> [n, M, len(NAMES)]"""
        n, M = idx.shape
        out = np.zeros((n, M, len(NAMES)), np.float32)
        for i in range(n):
            c = idx[i][valid[i]]
            a, b = self.start[c], self.end[c]
            ln = b - a
            assert (ln > 0).all()
            rr = np.concatenate([np.arange(x, y) for x, y in zip(a, b)])
            off = np.concatenate([[0], np.cumsum(ln)[:-1]])
            f = np.zeros((len(c), len(NAMES)))
            for E, q in zip(self.E, Q):
                s = (E[rr] @ q[i]).astype(np.float64)
                f[:, 0] += np.maximum.reduceat(s, off)
                for k, kap in enumerate(KAPPAS):
                    f[:, 1 + k] += np.log(np.add.reduceat(np.exp(kap * (s - 1.0)), off) / ln)
            out[i, valid[i]] = f / len(self.E)
        return out


def query_emb(X, kind, rows):
    o = np.argsort(rows)
    out = []
    for run in X.runs:
        m = np.load(os.path.join(run, 'emb_train_%s.npy' % kind), mmap_mode='r')
        e = np.empty((len(rows), m.shape[1]), np.float32)
        e[o] = np.asarray(m[rows[o]], np.float32)
        out.append(ip.unit(e))
    return out


def features(idx, nn, nbs, ex, ngames, use, norm=None):
    """rank-020 s15 features plus, for every exemplar score in `use`: z, z - best z, is-first; nobody: best z, gap 1-2."""
    valid = np.isfinite(nn)
    if norm is None:
        nn0 = np.where(valid, nn, np.nan)
        norm = dict(nn_mu=float(np.nanmean(nn0)), nn_sd=float(np.nanstd(nn0)), nb_mu=float(nbs.mean()), nb_sd=float(nbs.std()))
        for k in range(ex.shape[2]):
            norm['ex%d_mu' % k], norm['ex%d_sd' % k] = float(ex[..., k][valid].mean()), float(ex[..., k][valid].std())
    phi, psi, _ = ip._idc_features(idx, nn, nbs, norm, ngames)
    cp, cs = [phi], [psi]
    for k in use:
        z = np.where(valid, (ex[..., k] - norm['ex%d_mu' % k]) / norm['ex%d_sd' % k], -1e9)
        o = np.argsort(-z, axis=1)
        best, second = np.take_along_axis(z, o[:, :1], 1), np.take_along_axis(z, o[:, 1:2], 1)
        first = np.zeros_like(z)
        first[np.arange(len(z)), o[:, 0]] = 1.0
        zc = np.where(valid, z, 0.0)
        cp.append(np.stack([zc, np.where(valid, z - best, 0.0), first, first * phi[..., 4]], 2))
        cs.append(np.stack([best[:, 0], (best - second)[:, 0], (o[:, 0] == 0).astype(np.float64)], 1))
    return np.concatenate(cp, 2), np.concatenate(cs, 1), valid, norm


def logits(w, v, P, S, V):
    li = (P * w).sum(-1)
    li = torch.where(V, li, torch.full_like(li, -1e9))
    return torch.cat([li, (S * v).sum(-1, keepdim=True)], 1)


def fit(phi, psi, valid, pos, cover, F_IN=0.8, steps=400):
    N, M, _ = phi.shape
    P, S, V = (torch.as_tensor(x) for x in (phi, psi, valid))
    tgt_in = torch.as_tensor(np.where(cover, pos, M))
    V_out = V.clone()
    V_out[torch.arange(N)[torch.as_tensor(cover)], torch.as_tensor(pos[cover])] = False
    tgt_out = torch.full((N,), M)
    w = torch.zeros(phi.shape[2], dtype=torch.float64, requires_grad=True)
    v = torch.zeros(psi.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, v], lr=0.5, max_iter=steps, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F_IN * torch.nn.functional.cross_entropy(logits(w, v, P, S, V), tgt_in) + (1 - F_IN) * torch.nn.functional.cross_entropy(
            logits(w, v, P, S, V_out), tgt_out) + 1e-4 * ((w ** 2).sum() + (v ** 2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), v.detach()


def report(w, v, phi, psi, valid, pos, cover, title):
    with torch.no_grad():
        p = torch.softmax(logits(w, v, torch.as_tensor(phi), torch.as_tensor(psi), torch.as_tensor(valid)), 1).numpy()
        Vo = valid.copy()
        Vo[np.arange(len(Vo))[cover], pos[cover]] = False
        po = torch.softmax(logits(w, v, torch.as_tensor(phi), torch.as_tensor(psi), torch.as_tensor(Vo)), 1).numpy()
    M = phi.shape[1]
    tgt = np.where(cover, pos, M)
    top = p[:, :M].argmax(1)
    ptop = p[np.arange(len(p)), top]
    right = cover & (top == pos)
    say('%-34s log p(truth) %.4f | top-1 %.4f | top p > 0.5: %.3f (right %.3f), > 0.9: %.3f (right %.3f) | truth removed: log p(nobody) %.4f, top p > 0.5: %.3f' % (
        title, np.log(p[np.arange(len(p)), tgt]).mean(), right.mean(), (ptop > 0.5).mean(), right[ptop > 0.5].mean(), (ptop > 0.9).mean(),
        right[ptop > 0.9].mean(), np.log(po[:, M]).mean(), (po[:, :M].max(1) > 0.5).mean()))


def main():
    X = ip.Ctx('val')
    X.need_run()
    X.classes()
    rows, idx, nn, nbs, pos, cover = ip._val_pair(X)
    valid = np.isfinite(nn)
    tr = np.load(os.path.join(X.run, 'train_gids.npy'))
    assert not np.isin(rows, tr).any(), 'a held-out game is among the exemplars'
    ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
    f = os.path.join(X.dir, 'k1_ex_val%s.npy' % ip.TAG)
    if os.path.exists(f):
        ex = np.load(f)
    else:
        ex = Exemplars(X).feats(query_emb(X, 'own', rows), idx, valid)
        np.save(f, ex)
        say('wrote', f, ex.shape)
    for k, nm in enumerate(NAMES):
        e = ex[..., k]
        o = np.where(valid, e, -1e9).argmax(1)
        say('  %-6s alone: top-1 %.4f (encoder rows: %.4f) | true player %.3f, others %.3f (mean score)' % (
            nm, (cover & (o == pos)).mean(), (cover & (pos == 0)).mean(), e[np.arange(len(e))[cover], pos[cover]].mean(), e[valid].mean()))
    half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[rows]]
    for use in ((), (0,), (2,), (3,), (4,), (0, 2), (0, 3), (1, 3), (0, 1, 2, 3, 4)):
        phi, psi, valid_, _ = features(idx, nn, nbs, ex, ngames, use)
        w, v = fit(phi[half], psi[half], valid_[half], pos[half], cover[half])
        report(w, v, phi[~half], psi[~half], valid_[~half], pos[~half], cover[~half], 's15 + ' + ('+'.join(NAMES[k] for k in use) or '(nothing)'))


if __name__ == "__main__" and "calib" not in sys.argv[1:]:
    main()


def calib(use=(0, 2), R=8):
    """Refit the identity model with the exemplar features on ALL held-out identity queries, apply it to the calib opponent
    sides, and redo fit_a's grid: calib cross-entropy of stack + A (reads calib labels, as fit_a does)."""
    import evalkit as ek
    X = ip.Ctx('val')
    X.need_run()
    X.classes()
    P, _ = ip._load_params(legacy_a=True)
    rho = P['rho']
    rows, idx, nn, nbs, pos, cover = ip._val_pair(X)
    tr = np.load(os.path.join(X.run, 'train_gids.npy'))
    ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
    ex = np.load(os.path.join(X.dir, 'k1_ex_val%s.npy' % ip.TAG))
    lab = X.load('enc_lab_calib.npz')
    idx_c, nn_c, nbs_c = ip._both(X, lab, X.load('nb_calib.npz'))
    f = os.path.join(X.dir, 'k1_ex_calib%s.npy' % ip.TAG)
    if os.path.exists(f):
        ex_c = np.load(f)
    else:
        ex_c = Exemplars(X).feats(query_emb(X, 'opp', lab['rows']), idx_c, np.isfinite(nn_c))
        np.save(f, ex_c)
    d = X.draws('calib', R)
    stc = np.load(os.path.join(ip.OUT, 'stack_dev2calib.npz'))['logp'][:R]
    gidx = np.full(X.N, -1)
    gidx[lab['rows']] = np.arange(len(lab['rows']))
    posg = gidx[d['gids']]

    def ce(ql):
        ql = ql - np.logaddexp.reduce(ql, 2, keepdims=True)
        return float(-np.take_along_axis(ql, d['label'][:, :, None], 2).mean())

    def score(lp):
        return float(np.mean([ek.per_question_score(ek.decode_expscore(lp[k]), d['label'][k]).mean() for k in range(R)]))

    for u in ((), use):
        phi, psi, valid, norm = features(idx, nn, nbs, ex, ngames, u)
        w, v = fit(phi, psi, valid, pos, cover)
        phi_c, psi_c, valid_c, _ = features(idx_c, nn_c, nbs_c, ex_c, ngames, u, norm)
        li = np.where(valid_c, (phi_c * w.numpy()).sum(-1), -1e9)
        rel = li - (psi_c * v.numpy()).sum(-1, keepdims=True)
        o = np.argsort(-rel, axis=1)[:, :ip.TOPM]
        ci, cv = np.take_along_axis(idx_c, o, 1), np.take_along_axis(rel, o, 1)
        best = None
        for a in (0.75, 1.0, 1.5):
            for c0 in (1.0, 2.0, 3.0):
                p, pn = ip.lab_probs(ci, cv, a, c0)
                lp = ip.game_evidence_A(p, pn, X.plevel[ci], X.cond[lab['rows']], rho)[posg]
                LLa = np.empty((R, d['n'].shape[1], 10))
                for r in range(R):
                    g0, g1 = d['goff'][r], d['goff'][r + 1]
                    LLa[r] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
                val = ce(stc + LLa)
                if best is None or val < best[0]:
                    best = (val, a, c0, score(stc + LLa), pn.mean(), (p[:, 0] > 0.5).mean())
        say('calib, s15 + %-12s: stack x A CE %.4f score %.4f at a %.2f c0 %.1f | mean P(nobody) %.3f, top p > 0.5: %.3f' % (
            ('+'.join(NAMES[k] for k in u) or '(nothing)',) + best[:1] + best[3:4] + best[1:3] + best[4:]))


if __name__ == '__main__' and 'calib' in sys.argv[1:]:
    calib()
