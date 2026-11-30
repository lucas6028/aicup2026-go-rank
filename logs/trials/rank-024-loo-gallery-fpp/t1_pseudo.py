"""rank-024 t1: pseudo-labelled opponent sides for one self-training round of the style encoder (identity only).

    t1_pseudo.py <cfg> [thr=0.8]   ->  data/oppid/<cfg>/selftrain.npz  (gid, player_id of the recognised opponent)

A pool-B side (anonymous opponent of a gallery player's game) is kept when the config's own first-round recogniser
(encoder + NB, rank-020 softmax with the pool-B scale) gives one labelled gallery player more than `thr`.
Leak guards: owners and recognised players are gallery players of the config; no game of the left-out part is used.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import idpipe as ip  # noqa: E402

cfg = sys.argv[1]
thr = float(dict(a.split('=') for a in sys.argv[2:]).get('thr', 0.8))
X = ip.Ctx(cfg)
X.classes()
P, PB = ip._load_params()
lab = X.load('ens_lab_poolB.npz')
X.guard_lab(lab, 'ens_lab_poolB', True)
p, pn = ip.lab_probs(lab['idx'][:, :ip.TOPM], lab['val'][:, :ip.TOPM], PB['a'], PB['c0'])
m = p[:, 0] > thr
gid, who = lab['rows'][m], lab['idx'][m, 0]
ip.guard(X.gal_player[who].all() and X.gal_player[X.pid[gid]].all() and (X.cls_of_pid[who] >= 0).all(),
         '%s selftrain: owners and recognised players are gallery players / classes of the config' % cfg)
ok = X.hd[gid] <= 1
gid, who = gid[ok], who[ok]
own = np.bincount(X.pid[np.load(os.path.join(X.run, 'train_gids.npy'))], minlength=len(X.players))
add = np.bincount(who, minlength=len(X.players))
print('%s: %d of %d pool sides kept (p > %.2f, HD <= 1) = %.1f%% on top of %d own training games; players that gain a side: %d' % (
    cfg, len(gid), len(lab['rows']), thr, 100 * len(gid) / own.sum(), own.sum(), (add > 0).sum()))
for lo, hi in ((5, 20), (20, 40), (40, 80), (80, 160), (160, 400), (400, 10 ** 6)):
    mm = (own >= lo) & (own < hi)
    print('   classes with %d-%s own games: +%.1f%% sides' % (lo, hi if hi < 10 ** 5 else '', 100 * add[mm].sum() / max(own[mm].sum(), 1)))
np.savez(os.path.join(X.dir, 'selftrain.npz'), gid=gid.astype(np.int64), player_id=np.asarray(X.players)[who].astype(str), thr=thr)
print('wrote', os.path.join(X.dir, 'selftrain.npz'))
