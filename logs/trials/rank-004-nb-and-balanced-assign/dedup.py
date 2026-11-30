"""Step A: are Task 2 test games (or rotations of them) present verbatim in the training set?"""
import time
import numpy as np
from common2 import load_index, load_moves, load_tests, SYM

K = 40
t0 = time.time()
idx = load_index()
mv = load_moves()
rng = np.random.default_rng(0)
R = rng.integers(1, 2**63, size=K, dtype=np.uint64) | np.uint64(1)


def hash_rows(P):
    return (P.astype(np.uint64) * R).sum(axis=1)  # wraps mod 2^64


starts = idx.start.to_numpy()
hs = np.empty(len(idx), np.uint64)
for a in range(0, len(idx), 100_000):
    s = starts[a:a + 100_000]
    hs[a:a + 100_000] = hash_rows(np.asarray(mv[s[:, None] + np.arange(K)]))
order = np.argsort(hs)
hs_sorted = hs[order]
print(f"train prefix hashes {len(hs):,}  distinct {len(np.unique(hs)):,}  {time.time()-t0:.0f}s")

tests = load_tests()
games = [(qid, col, g, hd) for qid, col, gs, hds in tests for g, hd in zip(gs, hds)]
print(f"test questions {len(tests)}  games {len(games):,}  HD[1] games {sum(h for *_, h in games):,}")
hd_mixed = sum(1 for _, _, _, hds in tests if 0 < sum(hds) < len(hds))
print(f"questions with mixed HD within the question: {hd_mixed} / {len(tests)}")

Ptest = np.stack([g[:K] for _, _, g, _ in games])
hits = {}
for k in range(8):
    hk = hash_rows(SYM[k][Ptest])
    pos = np.searchsorted(hs_sorted, hk)
    pos = np.minimum(pos, len(hs_sorted) - 1)
    m = hs_sorted[pos] == hk
    hits[k] = np.flatnonzero(m)
    print(f"sym {k}: prefix hits {m.sum()}")

# confirm full-sequence matches for sym-0 hits
full = 0
for gi in hits[0][:2000]:
    h = hash_rows(Ptest[gi:gi + 1])[0]
    lo, hi = np.searchsorted(hs_sorted, h), np.searchsorted(hs_sorted, h, side="right")
    g = games[gi][2]
    for j in order[lo:hi]:
        r = idx.iloc[j]
        if r.n_moves == len(g) and np.array_equal(np.asarray(mv[r.start:r.start + r.n_moves]), g):
            full += 1
            break
print(f"full-sequence identical (sym 0, first {min(2000, len(hits[0]))} hits checked): {full}")
print(f"done {time.time()-t0:.0f}s")
