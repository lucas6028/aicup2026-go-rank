"""Do any two games share a long move prefix (any of the 8 board symmetries)?
train x train, test x train, test x test. Also a mid-game window (moves 40..90)."""
import sys, time
import numpy as np, pandas as pd
D = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data'
t0 = time.time()

def load(split):
    g = pd.read_csv(f'{D}/{split}_games.csv', usecols=['gid', 'n_moves', 'start'])
    m = np.load(f'{D}/{split}_moves.npy', mmap_mode='r')
    return g, m

def window(g, m, a, b):
    idx = g.start.values[:, None] + np.arange(a, b)[None, :]
    return np.asarray(m)[idx].astype(np.int64)

def syms(p):
    y, x = p // 19, p % 19
    out = []
    for k in range(8):
        yy, xx = y, x
        if k & 1: yy = 18 - yy
        if k & 2: xx = 18 - xx
        if k & 4: yy, xx = xx, yy
        out.append(yy * 19 + xx)
    return out

rng = np.random.default_rng(1)
def canon_hash(w):
    K = w.shape[1]
    coef = rng.integers(1, 2**61 - 1, size=K, dtype=np.int64).astype(np.uint64)
    hs = []
    for s in syms(w):
        with np.errstate(over='ignore'):
            h = ((s.astype(np.uint64) + np.uint64(7)) * coef[None, :]).sum(1, dtype=np.uint64)
        hs.append(h)
    return np.minimum.reduce(hs), hs[0]

gt, mt = load('train'); gq, mq = load('test')
print('loaded', len(gt), len(gq), time.time() - t0)
for (a, b) in [(0, 20), (0, 30), (0, 50), (40, 90)]:
    rng = np.random.default_rng(1)
    ct, rt = canon_hash(window(gt, mt, a, b))
    rng = np.random.default_rng(1)
    cq, rq = canon_hash(window(gq, mq, a, b))
    u, cnt = np.unique(ct, return_counts=True)
    print(f'window [{a},{b}): train groups with >1 game (canonical): {(cnt > 1).sum()}, games in them {cnt[cnt > 1].sum()};',
          f'raw-orientation: {(np.unique(rt, return_counts=True)[1] > 1).sum()}')
    print(f'   test in train (canonical): {np.isin(cq, ct).sum()}  raw: {np.isin(rq, rt).sum()};  test-test dup groups: {(np.unique(cq, return_counts=True)[1] > 1).sum()}')
print('done', time.time() - t0)
