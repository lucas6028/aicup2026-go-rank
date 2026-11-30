"""rank-024 k4: a second opening matcher over more moves as an identity feature? (validation gallery, identity only)

k3 showed that recognition hardly depends on the game length: who plays shows early. The NB opening matcher reads the
first 12 own moves. Here the same matcher over the first K = 20 / 30 own moves is added to the k1 model
(s15 + exemplar scores) as a second NB feature (z, z - best, is-first; nobody: best, gap 1-2).

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2dx IDPIPE_FIT=e2dx python k4_nb_long.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import idpipe as ip  # noqa: E402
import k1_exemplar as k1  # noqa: E402
import oppid  # noqa: E402

X = ip.Ctx('val')
X.need_run()
C = len(X.classes())
rows, idx, nn, nbs, pos, cover = ip._val_pair(X)
valid = np.isfinite(nn)
tr = np.load(os.path.join(X.run, 'train_gids.npy'))
assert not np.isin(rows, tr).any()
ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
ex = ip._ex_for(X, 'val', X.load('enc_lab_val.npz'))
in_train = np.zeros(X.N, bool)
in_train[tr] = True
cand_cls = X.cls_of_pid[idx]
half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[rows]]
phi, psi, _, norm = ip._idc_features(idx, nn, nbs, None, ngames, ex)
w, v = k1.fit(phi[half], psi[half], valid[half], pos[half], cover[half])
k1.report(w, v, phi[~half], psi[~half], valid[~half], pos[~half], cover[~half], 'k1 model')
for K in (12, 20, 30):
    first = oppid.first_plies(X.mv, X.g['start'].to_numpy(), 2 * K + 2)
    sc = np.zeros(idx.shape, np.float64)
    for black in (True, False):
        T = oppid.CondTokens([first], black, K=K)
        r = np.where(in_train & (X.is_b == black))[0]
        M = oppid.CondMatcher(T, r, X.cls_of_pid[X.pid[r]], C, mu=ip.MU)
        sel = np.where(X.is_b[rows] == black)[0]                       # held-out OWN sides of this colour
        for s0 in range(0, len(sel), 1000):
            ii = sel[s0:s0 + 1000]
            sc[ii] = np.take_along_axis(M.scores(rows[ii]), cand_cls[ii], 1)
        del M, T
    if K == 12:
        print('K = 12 reproduces nb_val.npz: max |difference| %.4f' % np.abs(sc - nbs).max(), flush=True)
    z = np.where(valid, (sc - sc[valid].mean()) / sc[valid].std(), -1e9)
    o = np.argsort(-z, axis=1)
    best, second = np.take_along_axis(z, o[:, :1], 1), np.take_along_axis(z, o[:, 1:2], 1)
    fst = np.zeros_like(z)
    fst[np.arange(len(z)), o[:, 0]] = 1.0
    print('K = %d alone inside the candidate list: top-1 %.4f' % (K, (cover & (o[:, 0] == pos)).mean()))
    P2 = np.concatenate([phi, np.stack([np.where(valid, z, 0.0), np.where(valid, z - best, 0.0), fst], 2)], 2)
    S2 = np.concatenate([psi, np.stack([best[:, 0], (best - second)[:, 0]], 1)], 1)
    w, v = k1.fit(P2[half], S2[half], valid[half], pos[half], cover[half])
    k1.report(w, v, P2[~half], S2[~half], valid[~half], pos[~half], cover[~half], 'k1 model + NB over %d own moves' % K)
