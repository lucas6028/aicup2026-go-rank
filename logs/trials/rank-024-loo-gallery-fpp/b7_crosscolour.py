"""rank-024 b7: can a question prototype of one colour find the same player's sides of the OTHER colour? (identity only)

A question holds one colour, so its prototype matches the player's other-colour sides at chance (b1: 0.028 at 1e-3).
Gallery players have games of both colours: learn a linear map from a player's black-game mean embedding to his
white-game mean (and back) by ridge regression on gallery classes, apply it to the calib questions' prototypes and
re-run the b1 benchmark on the other-colour positives. Encoder: one whose own-side embeddings cover every game.

    b7_crosscolour.py [run=sid_val_s7]
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src')); sys.path.insert(0, HERE)
import oppid, stacker
from b1_bbench import OUT, unit, R, owner_index
OPTS = dict(a.split('=', 1) for a in sys.argv[1:])
RUN = os.path.join(oppid.DATA, 'sid', OPTS.get('run', 'sid_val_s7'))
g, _ = oppid.load_train(); part = g['player_id'].map(oppid.split_players()).to_numpy(); pid, players = g['player_id'].factorize()
is_b = (g['color'] == 'B').to_numpy(); hd = g['hd'].to_numpy()
own = np.load(os.path.join(RUN, 'emb_train_own.npy'), mmap_mode='r'); opp = np.load(os.path.join(RUN, 'emb_train_opp.npy'), mmap_mode='r')
rs = np.random.default_rng(0).choice(np.where(part == 'gallery')[0], 50000, replace=False)
MU = np.asarray(opp[np.sort(rs)], np.float32).mean(0)
cen = lambda x: unit(np.asarray(x, np.float32) - MU[None, :])
tr = np.sort(np.load(os.path.join(RUN, 'train_gids.npy')))
assert (part[tr] == 'gallery').all()
E = own.shape[1]
sums = {c: np.zeros((len(players), E), np.float32) for c in (True, False)}; cnt = {c: np.zeros(len(players)) for c in (True, False)}
for s0 in range(0, len(tr), 100000):
    r = tr[s0:s0 + 100000]; e = cen(own[r])
    for c in (True, False):
        m = is_b[r] == c
        np.add.at(sums[c], pid[r[m]], e[m]); np.add.at(cnt[c], pid[r[m]], 1)
ok = np.where((cnt[True] >= 15) & (cnt[False] >= 15))[0]
MB, MW = unit(sums[True][ok]), unit(sums[False][ok])
rng = np.random.default_rng(0); te = rng.random(len(ok)) < 0.1
print('gallery classes with >= 15 games of each colour: %d (10%% held out to pick the ridge)' % len(ok))
print('cosine(black mean, white mean) of the same player: %.3f; of different players: %.3f' % ((MB * MW).sum(1).mean(), (MB[:500] @ MW[500:1000].T).mean()))
maps = {}
for lam in (0.01, 0.1, 1.0, 10.0):
    out = []
    for nm, A, B in (('B->W', MB, MW), ('W->B', MW, MB)):
        M = np.linalg.solve(A[~te].T @ A[~te] + lam * np.eye(E), A[~te].T @ B[~te])
        pred = unit(A[te] @ M)
        own_c = (pred * B[te]).sum(1).mean(); rank = ((pred @ B[te].T) > (pred * B[te]).sum(1)[:, None]).sum(1)
        out.append('%s: cosine to the true other-colour mean %.3f, true player is the nearest of %d held-out for %.3f' % (nm, own_c, te.sum(), (rank == 0).mean()))
        maps[(lam, nm)] = M
    print('ridge %.2f | ' % lam + ' | '.join(out))
    base = '   (no map: nearest for %.3f / %.3f)' % ((((MB[te] @ MW[te].T) > (MB[te] * MW[te]).sum(1)[:, None]).sum(1) == 0).mean(), (((MW[te] @ MB[te].T) > (MW[te] * MB[te]).sum(1)[:, None]).sum(1) == 0).mean())
print(base)
# ---- benchmark on calib questions
s = np.load(os.path.join(OUT, 'sets.npz')); meta = np.load(os.path.join(OUT, 'meta.npz'))
pos, dis, same, owner = s['pos'], s['dis'], s['same'], s['owner']; npos = len(pos)
owner_q = owner_index(meta['qpid'], owner)
d = stacker.calib_draws(R=200, seed=0); gids = d['gids'][:d['goff'][R]]; n = d['n'][:R]; Q = n.shape[1]
prof = np.repeat(np.arange(R * Q), n.ravel())
eq = cen(np.asarray(own[np.sort(gids)], np.float32)[np.argsort(np.argsort(gids))])
P = np.zeros((R * Q, E), np.float32); np.add.at(P, prof, eq); P = unit(P)
qblack = meta['qblack'].ravel()
Epos = cen(np.asarray(own[np.sort(pos)], np.float32)[np.argsort(np.argsort(pos))]); Edis = cen(opp[dis])
side_black = np.concatenate([is_b[pos], ~is_b[dis]])
def bench(Pother, title):
    """other-colour positives against other-colour distractors, with prototypes Pother [RQ, E]."""
    res = []
    for fpr in (1e-3, 1e-4):
        hits = []
        for r in range(R):
            Pr = Pother[r * Q:(r + 1) * Q]; qb = qblack[r * Q:(r + 1) * Q]
            Sd = Edis @ Pr.T; Sd = np.where((side_black[npos:][:, None] != qb[None, :]), Sd, -9.0)     # distractors of the OTHER colour
            ncol = (side_black[npos:][:, None] != qb[None, :]).sum(0)
            kk = np.maximum(1, np.round(fpr * ncol).astype(int))
            thr = (-np.sort(-Sd, axis=0))[kk - 1, np.arange(Q)]
            m = ~same
            Sp = (Epos[m] * Pr[owner_q[m, r]]).sum(1)
            hits.append(Sp > thr[owner_q[m, r]])
        res.append(np.mean(hits))
    print('%-46s other-colour recall at 1e-3 / 1e-4: %.3f / %.3f' % (title, res[0], res[1]))
bench(P, 'prototype as it is')
for lam in (0.1, 1.0, 10.0):
    Pt = np.where(qblack[:, None], unit(P @ maps[(lam, 'B->W')]), unit(P @ maps[(lam, 'W->B')]))
    bench(Pt, 'prototype mapped to the other colour, ridge %.1f' % lam)
    bench(unit(Pt + P), '   mapped + original, ridge %.1f' % lam)
