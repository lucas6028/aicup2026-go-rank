"""Does Task 1's other trick (forced one-to-one assignment) transfer to Task 2?
Rank analogue: force a balanced answer distribution (cap per rank) with a capacity-constrained assignment
on the CNN's per-question expected score. Uses the saved S002 logits (rank-003)."""
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment

T2 = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project"
sys.path.insert(0, T2 + r"\src")
from rank_aggregate import aggregate, GAIN, K, LEVELS  # noqa: E402

TR = T2 + r"\logs\trials\rank-003-aggregation-rules"


def balanced(E, cap):
    """assign each question one rank, each rank used at most cap[r] times, maximise sum E[q, r]"""
    cols = np.repeat(np.arange(K), cap)
    r, c = linear_sum_assignment(-E[:, cols])
    out = np.empty(len(E), int); out[r] = cols[c]
    return out


v = np.load(TR + r"\rank_logits_val.npz")
y = v["labels"]
_, prod_p, cnt = aggregate(v["logits"], v["gq"], len(y))
E = prod_p @ GAIN.T                       # expected Task 2 score of answering each rank
base = prod_p.argmax(1)
print(f"val {len(y)} q, true dist {np.bincount(y, minlength=K).tolist()}")
print(f"  logprob-argmax (S002 rule)  score {GAIN[base, y].mean():.4f}  dist {np.bincount(base, minlength=K).tolist()}")
for slack in (1.0, 1.1, 1.25):
    cap = np.full(K, int(np.ceil(len(y) / K * slack)))
    pred = balanced(E, cap)
    d = GAIN[pred, y] - GAIN[base, y]
    print(f"  balanced cap x{slack:<4}        score {GAIN[pred, y].mean():.4f}  "
          f"({d.mean():+.4f} +- {d.std(ddof=1)/np.sqrt(len(y)):.4f})  changed {(pred != base).sum()}")
# robustness: what if the true distribution is NOT uniform? subsample val to a skewed distribution
rng = np.random.default_rng(0)
w = np.array([3, 3, 2, 2, 1, 1, 1, 0.5, 0.5, 0.5]); w = w / w.sum()
for trial in range(3):
    keep = np.concatenate([rng.choice(np.flatnonzero(y == r), size=int(round(w[r] * 800)), replace=False)
                           for r in range(K)])
    Ek, yk, bk = E[keep], y[keep], base[keep]
    pk = balanced(Ek, np.full(K, int(np.ceil(len(yk) / K))))
    print(f"  skewed truth {np.bincount(yk, minlength=K).tolist()}: argmax {GAIN[bk, yk].mean():.4f}"
          f"  balanced {GAIN[pk, yk].mean():.4f}")

# realistic alternative: test ranks in proportion to players per rank (how Task1 make_val_exam samples)
PLAYERS = {"D": 890, "C": 817, "B": 1048, "A": 1582, "1D": 433, "2D": 610, "3D": 618, "4D": 640, "5D": 658, "6D": 711}
wp = np.array([PLAYERS[l] for l in LEVELS], float); wp /= wp.sum()
diffs = []
for trial in range(200):
    keep = np.concatenate([rng.choice(np.flatnonzero(y == r), size=int(round(wp[r] * 400)), replace=False)
                           for r in range(K)])
    Ek, yk, bk = E[keep], y[keep], base[keep]
    pk = balanced(Ek, np.full(K, int(np.ceil(len(yk) / K))))
    diffs.append(GAIN[pk, yk].mean() - GAIN[bk, yk].mean())
diffs = np.array(diffs)
print(f"  player-proportional truth {np.round(wp * 400).astype(int).tolist()}, 200 draws of 400 q, cap 40: "
      f"balanced - argmax mean {diffs.mean():+.4f}, 10/50/90 pct {np.percentile(diffs, [10, 50, 90]).round(4).tolist()}")

t = np.load(TR + r"\rank_logits_test.npz")
q = t["qids"]
_, tp, _ = aggregate(t["logits"], t["gq"], len(q))
for pre in ("pub_", "priv_"):
    m = np.array([s.startswith(pre) for s in q])
    a = tp[m].argmax(1)
    b = balanced(tp[m] @ GAIN.T, np.full(K, int(m.sum() // K)))
    print(f"test {pre:5s} S002 dist {np.bincount(a, minlength=K).tolist()}  -> balanced changes {(a != b).sum()} / {m.sum()}")
