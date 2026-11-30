"""rank-024 k2: do same-colour exemplars add to k1's exemplar features? (validation gallery, identity only)

k1 scores a side against all training games of a candidate. A player's black and white games differ (openings), so
here the max and the kde16 are also taken over the candidate's games of the SAME colour as the query side only.

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2d IDPIPE_FIT=e2d python k2_exemplar_colour.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import idpipe as ip  # noqa: E402
import k1_exemplar as k1  # noqa: E402

X = ip.Ctx('val')
X.need_run()
X.classes()
rows, idx, nn, nbs, pos, cover = ip._val_pair(X)
valid = np.isfinite(nn)
tr = np.load(os.path.join(X.run, 'train_gids.npy'))
ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
ex = np.load(os.path.join(X.dir, 'k1_ex_val%s.npy' % ip.TAG))
f = os.path.join(X.dir, 'k2_exsc_val%s.npy' % ip.TAG)
if os.path.exists(f):
    sc = np.load(f)
else:
    E = k1.Exemplars(X)
    Q = k1.query_emb(X, 'own', rows)
    qb = X.is_b[rows]                                  # colour of the query side (own side of a held-out game)
    eb = X.is_b[E.gid]                                 # colour of every exemplar side
    sc = np.zeros(idx.shape + (3,), np.float32)        # max, kde16 over same-colour games; share of same-colour games
    for i in range(len(rows)):
        c = idx[i][valid[i]]
        out = np.zeros((len(c), 3))
        for j, p in enumerate(c):
            sl = slice(E.start[p], E.end[p])
            m = eb[sl] == qb[i]
            out[j, 2] = m.mean()
            if not m.any():
                m = np.ones_like(m)
            for Em, q in zip(E.E, Q):
                s = (Em[sl][m] @ q[i]).astype(np.float64)
                out[j, 0] += s.max() / len(E.E)
                out[j, 1] += np.log(np.exp(16.0 * (s - 1.0)).mean()) / len(E.E)
        sc[i, valid[i]] = out
    np.save(f, sc)
allf = np.concatenate([ex, sc[..., :2]], 2)             # 0 max, 1 kde8, 2 kde16, 3 kde32, 4 kde64, 5 max same colour, 6 kde16 same colour
k1.NAMES = k1.NAMES + ['max_sc', 'kde16_sc']
half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[rows]]
for use in ((0, 2), (5, 6), (0, 2, 5, 6), (0, 2, 5), (2, 5)):
    phi, psi, v_, _ = k1.features(idx, nn, nbs, allf, ngames, use)
    w, v = k1.fit(phi[half], psi[half], v_[half], pos[half], cover[half])
    k1.report(w, v, phi[~half], psi[~half], v_[~half], pos[~half], cover[~half], 's15 + ' + '+'.join(k1.NAMES[k] for k in use))
