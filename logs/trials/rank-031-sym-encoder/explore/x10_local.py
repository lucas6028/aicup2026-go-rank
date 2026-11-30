"""Is there period structure inside a player's file that the style embedding can see?

For gallery players (val config) with many even games whose opponent is confidently recognised: do two games of the SAME
owner whose own-side embeddings are close have opponents of more similar level than two random games of that owner?
(Same colour, HD0 only.) If yes, a recognised opponent's profile could be localised around the query game.
Training labels of gallery players only; nothing fitted."""
import os, sys
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'; os.environ['IDPIPE_RUNS'] = 'val:sid_val_d20,sid_val_w192'
import idpipe
P, PB = idpipe._load_params()
X = idpipe.Ctx('val'); X.classes()
labB = X.load('ens_lab_poolB.npz')
p, pn = idpipe.lab_probs(labB['idx'][:, :12], labB['val'][:, :12], PB['a'], PB['c0'])
rows = labB['rows']
k = (p[:, 0] >= 0.8) & (X.cond[rows] == 0)
rows, opp = rows[k], labB['idx'][k, 0]
owner = X.pid[rows]; olev = X.plevel[opp].astype(float); isb = X.is_b[rows]
print('confident even-game sides:', len(rows))
E = [np.load(os.path.join(R, 'data', 'sid', r, 'emb_train_%s.npy'), mmap_mode='r') if False else None for r in ()]
own_e = [np.load(os.path.join(R, 'data', 'sid', r, 'emb_train_own.npy'), mmap_mode='r') for r in ('sid_val_d20', 'sid_val_w192')]
opp_e = [np.load(os.path.join(R, 'data', 'sid', r, 'emb_train_opp.npy'), mmap_mode='r') for r in ('sid_val_d20', 'sid_val_w192')]
rng = np.random.default_rng(0)
o = np.argsort(owner, kind='stable'); rows, opp, owner, olev, isb = rows[o], opp[o], owner[o], olev[o], isb[o]
u, s0, cnt = np.unique(owner, return_index=True, return_counts=True)
res = {'own': [], 'opp': []}
nown = 0
for ui, a, c in zip(u, s0, cnt):
    for col in (True, False):
        ix = np.arange(a, a + c)[isb[a:a + c] == col]
        if len(ix) < 25: continue
        if len(ix) > 300: ix = rng.choice(ix, 300, replace=False)
        nown += 1
        lv = olev[ix]
        if lv.std() == 0: continue
        gr = np.sort(rows[ix]); order = np.argsort(rows[ix]); lv = lv[order]; who = opp[ix][order]
        for side, embs in (('own', own_e), ('opp', opp_e)):
            S = 0
            for e in embs:
                v = np.asarray(e[gr], np.float32); v = v - v.mean(0); v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
                S = S + v @ v.T
            np.fill_diagonal(S, -9)
            S[who[:, None] == who[None, :]] = -9                     # never pair two games against the same opponent
            nn1 = S.argmax(1)
            valid = S.max(1) > -8
            d_nn = np.abs(lv - lv[nn1])[valid]
            perm = rng.permutation(len(lv))
            ok2 = (who != who[perm]) & valid
            d_rand = np.abs(lv - lv[perm])[ok2]
            # global random-pair expectation for this owner
            D = np.abs(lv[:, None] - lv[None, :]); m = who[:, None] != who[None, :]
            res[side].append((d_nn.mean(), D[m].mean(), len(lv), lv.std()))
for side in ('own', 'opp'):
    r = np.array(res[side]); w = r[:, 2]
    print('%s-side embedding (centred per owner): owners x colour %d | mean |opp level diff|: nearest-embedding pair %.4f vs random pair of the same owner %.4f (ratio %.3f) | within-owner sd of opp level %.3f' % (
        side, len(r), np.average(r[:, 0], weights=w), np.average(r[:, 1], weights=w), np.average(r[:, 0], weights=w) / np.average(r[:, 1], weights=w), np.average(r[:, 3], weights=w)))
    # by file-size tercile
    q = np.quantile(r[:, 2], [0.33, 0.67])
    for lo, hi in ((0, q[0]), (q[0], q[1]), (q[1], 1e9)):
        m = (r[:, 2] >= lo) & (r[:, 2] < hi)
        print('    sides per owner-colour in [%d, %d): nn %.4f random %.4f' % (lo, min(hi, 99999), np.average(r[m, 0], weights=w[m]), np.average(r[m, 1], weights=w[m])))
