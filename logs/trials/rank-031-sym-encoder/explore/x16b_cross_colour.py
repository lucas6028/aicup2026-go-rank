"""Do test questions come in black / white pairs of one player? Label-free on test.

Question embedding as in x16 (two encoders, mean of unit game embeddings, centred per colour). For every black
question: the cosine to every white question. Statistics that react to hidden partners:
  - mutual nearest neighbours (B's nearest W has that B as its nearest B),
  - the gap between the best and the second-best match,
  - the score of the best one-to-one assignment against the same after shuffling.
Reference on dev players under the leave-dev-out encoders, built to the test's size: pools of n_B black and n_W
white draws in which a share f of the players has BOTH a black and a white draw (f = 0, 0.25, 0.5, 1)."""
import os, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

def qemb(runs, name, groups):
    out = []
    for run in runs:
        e = np.load(os.path.join('data', 'sid', run, name), mmap_mode='r')
        out.append(unit(np.stack([unit(np.asarray(e[r], dtype=np.float32)).mean(0) for r in groups])))
    return np.concatenate(out, 1)

def stats(EB, EW, tag, truth=None):
    EB = unit(EB - EB.mean(0)); EW = unit(EW - EW.mean(0))
    S = EB @ EW.T
    nb = S.argmax(1); nw = S.argmax(0)
    mutual = (nw[nb] == np.arange(len(EB)))
    srt = np.sort(S, 1); gap = srt[:, -1] - srt[:, -2]
    r, c = linear_sum_assignment(-S)
    tot = S[r, c].mean()
    line = '%-34s B %3d W %3d | mutual-nearest share %.3f | best cosine mean %.3f | gap best-second %.4f | assignment mean %.4f' % (
        tag, len(EB), len(EW), mutual.mean(), srt[:, -1].mean(), gap.mean(), tot)
    if truth is not None:
        has = truth >= 0
        line += ' | true partner: nearest %.3f, mutual %.3f, assigned %.3f' % ((nb[has] == truth[has]).mean() if has.any() else np.nan,
                                                                             (mutual[has] & (nb[has] == truth[has])).mean() if has.any() else np.nan,
                                                                             (c[np.searchsorted(r, np.flatnonzero(has))] == truth[has]).mean() if has.any() else np.nan)
    print(line, flush=True)
    return mutual.mean(), gap.mean(), tot

rng = np.random.default_rng(0)
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize(); is_b = (g['color'] == 'B').to_numpy(); hdv = g['hd'].to_numpy()
cls = set(open('data/sid/sid_xdev_d20_sym/classes.txt', encoding='utf8').read().split())
out_cls = np.array([p not in cls for p in players])
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
SZ = (5, 10, 15, 20)
GB, GW, both = [], [], []
for T in np.where(out_cls)[0]:
    gt = order[s0[T]:s1[T]]; gt = gt[hdv[gt] <= 1]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    if len(gb) < 5 or len(gw) < 5: continue
    GB.append(np.sort(rng.choice(gb, int(rng.choice([s for s in SZ if s <= len(gb)])), replace=False)))
    GW.append(np.sort(rng.choice(gw, int(rng.choice([s for s in SZ if s <= len(gw)])), replace=False)))
XR = ['sid_xdev_d20_sym', 'sid_xdev_w192_sym']
EBd, EWd = qemb(XR, 'emb_train_own.npy', GB), qemb(XR, 'emb_train_own.npy', GW)
P = len(GB); print('dev-side players with both colours: %d' % P, flush=True)
# test
t = oppid.load_test()[0]
tq, qn = t['question_id'].factorize(); groups = [np.where(tq == i)[0] for i in range(len(qn))]
col = t.groupby(tq)['color'].first().to_numpy()
TR = ['sid_all_d20_sym', 'sid_all_w192_sym']
ET = qemb(TR, 'emb_test_own.npy', groups)
nB, nW = int((col == 'B').sum()), int((col == 'W').sum())
print('test: B %d W %d' % (nB, nW), flush=True)
res_t = stats(ET[col == 'B'], ET[col == 'W'], 'TEST')
# shuffled test reference for the assignment (rows permuted has no effect on the assignment; use dev instead)
m = min(P // 2, 250)
for f in (0.0, 0.25, 0.5, 1.0):
    acc = []
    for rep in range(5):
        perm = rng.permutation(P)
        k = int(round(f * m))
        pb = perm[:m]                                   # players giving a black draw
        pw = np.concatenate([perm[:k], perm[m:2 * m - k]])   # k of them also give the white draw, the rest are other players
        truth = np.full(m, -1); truth[:k] = np.arange(k)
        sh = rng.permutation(m); pw = pw[sh]; inv = np.argsort(sh); truth[:k] = inv[:k]
        acc.append(stats(EBd[pb], EWd[pw], 'dev pool, paired share %.2f (rep %d)' % (f, rep), truth))
    print('   mean over reps: mutual %.3f gap %.4f assignment %.4f' % tuple(np.mean(acc, 0)), flush=True)
# the same statistics on test restricted to m per colour, to compare at equal pool size
for rep in range(5):
    ib = rng.choice(np.flatnonzero(col == 'B'), m, replace=False); iw = rng.choice(np.flatnonzero(col == 'W'), m, replace=False)
    stats(ET[ib], ET[iw], 'TEST subsample %d per colour (rep %d)' % (m, rep))
