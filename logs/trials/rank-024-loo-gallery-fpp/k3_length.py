"""rank-024 k3: does the identity model gain from knowing the game length? (validation gallery, identity only)

A side with few moves says less about who plays. Added to the k1 model (s15 + max + kde16): L = log(n_moves / 200),
candidate features enc z * L and max z * L, nobody features L and best enc z * L.

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2dx IDPIPE_FIT=e2dx python k3_length.py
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
tr = np.load(os.path.join(X.run, 'train_gids.npy'))
ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
ex = ip._ex_for(X, 'val', X.load('enc_lab_val.npz'))
L = np.log(np.clip(X.g['n_moves'].to_numpy()[rows], 20, 400) / 200.0)
print('game length of the held-out games: quartiles', np.percentile(X.g['n_moves'].to_numpy()[rows], [5, 25, 50, 75, 95]))
half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[rows]]
phi, psi, valid, norm = ip._idc_features(idx, nn, nbs, None, ngames, ex)
for name, P2, S2 in (
        ('k1 model', phi, psi),
        ('+ nobody: L', phi, np.concatenate([psi, L[:, None]], 1)),
        ('+ nobody: L, best enc * L', phi, np.concatenate([psi, L[:, None], (psi[:, 1] * L)[:, None]], 1)),
        ('+ all four', np.concatenate([phi, phi[..., :1] * L[:, None, None], phi[..., 8:9] * L[:, None, None]], 2),
         np.concatenate([psi, L[:, None], (psi[:, 1] * L)[:, None]], 1))):
    w, v = k1.fit(P2[half], S2[half], valid[half], pos[half], cover[half])
    k1.report(w, v, P2[~half], S2[~half], valid[~half], pos[~half], cover[~half], name)
    for lo, hi in ((0, 150), (150, 250), (250, 1000)):
        m = ~half & (X.g['n_moves'].to_numpy()[rows] >= lo) & (X.g['n_moves'].to_numpy()[rows] < hi)
        k1.report(w, v, P2[m], S2[m], valid[m], pos[m], cover[m], '    moves %d-%d (%d)' % (lo, hi, m.sum()))
