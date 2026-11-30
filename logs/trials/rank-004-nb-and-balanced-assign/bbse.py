"""Estimate the test rank distribution from the S002 predicted distribution (confusion-matrix inversion)."""
import sys
import numpy as np
from scipy.optimize import nnls
T2 = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project"
sys.path.insert(0, T2 + r"\src")
from rank_aggregate import aggregate, K
TR = T2 + r"\logs\trials\rank-003-aggregation-rules"
v = np.load(TR + r"\rank_logits_val.npz"); y = v["labels"]
_, pv, _ = aggregate(v["logits"], v["gq"], len(y)); a = pv.argmax(1)
C = np.zeros((K, K)); np.add.at(C, (a, y), 1); C /= C.sum(0, keepdims=True)   # P(pred | true)
t = np.load(TR + r"\rank_logits_test.npz"); q = t["qids"]
_, tp, _ = aggregate(t["logits"], t["gq"], len(q))
for pre in ("pub_", "priv_"):
    m = np.array([s.startswith(pre) for s in q]); n = m.sum()
    obs = np.bincount(tp[m].argmax(1), minlength=K)
    est, res = nnls(C, obs.astype(float))
    print(f"{pre:5s} est. true counts {np.round(est).astype(int).tolist()} (sum {est.sum():.0f}), residual {res:.1f}")
    # residual if truth were exactly uniform, vs. bootstrap residuals of balanced val subsamples
    unif = C @ np.full(K, n / K)
    print(f"       predicted-if-uniform {np.round(unif).astype(int).tolist()}  observed {obs.tolist()}"
          f"  L2 gap {np.linalg.norm(obs - unif):.1f}")
rng = np.random.default_rng(0); gaps = []
for _ in range(2000):
    k = np.concatenate([rng.choice(np.flatnonzero(y == r), 40, replace=False) for r in range(K)])
    gaps.append(np.linalg.norm(np.bincount(a[k], minlength=K) - C @ np.full(K, 40.0)))
print("L2 gap of truly balanced 400-question val subsets: 50/90/99 pct",
      np.percentile(gaps, [50, 90, 99]).round(1).tolist())
