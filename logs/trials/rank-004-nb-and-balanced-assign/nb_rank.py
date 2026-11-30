"""Steps B + C: can the Task 1 Naive Bayes technique help Task 2 (rank)?

B. Player-overlap test. Match each test question against every training player (same colour) with
   the Task 1 tokens and weights. Calibrate the top-1 margin with held-out questions whose player
   (a) is still in the gallery, or (b) is masked out. If test margins look like (a), test players are
   training players and "identify the player, copy the rank" would work.
C. Direct port. Naive Bayes with the 10 ranks (per colour) as the "candidates", trained on players
   that are disjoint from the held-out questions. Scored with the Task 2 metric.
"""
import time, json, sys
import numpy as np
import scipy.sparse as sp
from common2 import load_index, load_moves, load_tests, task2_score, RANKS, R2I

t0 = time.time()
rng = np.random.default_rng(0)
FAM = {"op": 20 * 362, "bg": 362 * 362, "rs": 3 * 82, "ln": 18, "sf": 27, "len": 24}
W_T1 = {"op": 4, "bg": 4, "rs": 2, "ln": 1, "sf": 2}          # Task 1 best_config weights
ALPHA = 0.1


def tokenize(moves, starts, lens, par):
    """Vectorised port of Task1 features.game_tokens (sym=False). Returns {fam: (game_idx, token)}."""
    G = len(lens)
    gi = np.repeat(np.arange(G), lens)
    i = np.arange(len(moves)) - np.repeat(starts, lens)
    parr = np.repeat(par, lens)
    nrep = np.repeat(lens, lens)
    own = (i % 2) == parr
    p = moves.astype(np.int64)
    y, x = p // 19, p % 19
    j = (i - parr) // 2
    ph = np.where(j < 25, 0, np.where(j < 75, 1, 2))
    onb = p < 361
    out = {}
    m = own & (j < 20)
    out["op"] = (gi[m], (j * 362 + p)[m])
    nxt = np.zeros_like(p); nxt[:-2] = p[2:]
    m2 = m & (i + 2 < nrep)
    out["bg"] = (gi[m2], (p * 362 + nxt)[m2])
    prev = np.zeros_like(p); prev[1:] = p[:-1]
    m3 = own & (i >= 1) & onb & (prev < 361)
    dx, dy = x - prev % 19, y - prev // 19
    far = np.maximum(np.abs(dx), np.abs(dy)) > 4
    rs = np.where(far, ph * 82 + 81, ph * 82 + (dx + 4) * 9 + (dy + 4))
    out["rs"] = (gi[m3], rs[m3])
    line = np.minimum(np.minimum(x, y), np.minimum(18 - x, 18 - y)) + 1
    m4 = own & onb
    out["ln"] = (gi[m4], (ph * 6 + np.minimum(line, 6) - 1)[m4])
    prev2 = np.zeros_like(p); prev2[2:] = p[:-2]
    m5 = own & (j >= 1) & onb & (prev2 < 361)
    d = np.maximum(np.abs(x - prev2 % 19), np.abs(y - prev2 // 19))
    out["sf"] = (gi[m5], (ph * 9 + np.minimum(d, 8))[m5])
    out["len"] = (np.arange(G), np.minimum(lens // 20, 23))
    return out


def to_rows(tok, rowmap, nrows):
    res = {}
    for f, (g, t) in tok.items():
        r = rowmap[g]
        k = r >= 0
        res[f] = sp.csr_matrix((np.ones(k.sum(), np.float32), (r[k], t[k])), shape=(nrows, FAM[f]))
    return res


# ---------------- data, held-out questions ----------------
idx = load_index()
mv = load_moves()
pids, pidx = np.unique(idx.player_id.to_numpy(), return_inverse=True)
NP = len(pids)
col = (idx.color.to_numpy() == "W").astype(np.int64)        # 0 = B, 1 = W
prank = np.zeros(NP, np.int64)
prank[pidx] = idx["rank"].map(R2I).to_numpy()

tests = load_tests()
test_ng = np.array([len(g) for _, _, g, _ in tests])
cnt = np.zeros((NP, 2), np.int64)
np.add.at(cnt, (pidx, col), 1)
H, q_games, q_col, q_rank = [], [], [], []
for r in range(10):
    elig = np.flatnonzero((prank == r) & (cnt.max(1) >= 40))
    for pl in rng.choice(elig, size=min(60, len(elig)), replace=False):
        c = int(cnt[pl, 1] > cnt[pl, 0])
        rows = np.flatnonzero((pidx == pl) & (col == c))
        n = int(rng.choice(test_ng))
        q_games.append(rng.choice(rows, size=n, replace=False))
        H.append(pl); q_col.append(c); q_rank.append(r)
H, q_col, q_rank = np.array(H), np.array(q_col), np.array(q_rank)
NQ = len(H)
row_q = np.full(len(idx), -1, np.int64)
for qi, g in enumerate(q_games):
    row_q[g] = qi
print(f"held-out questions {NQ} (players disjoint), mean games {np.mean([len(g) for g in q_games]):.1f}"
      f"  test mean games {test_ng.mean():.1f}  [{time.time()-t0:.0f}s]", flush=True)

# ---------------- one pass over the 1M training games ----------------
gal = {f: sp.csr_matrix((NP * 2, v), dtype=np.float32) for f, v in FAM.items()}
qry = {f: sp.csr_matrix((NQ, v), dtype=np.float32) for f, v in FAM.items()}
st, ln_ = idx.start.to_numpy(), idx.n_moves.to_numpy()
CH = 20_000
for a in range(0, len(idx), CH):
    b = min(a + CH, len(idx))
    base = st[a]
    moves = np.asarray(mv[base: st[b - 1] + ln_[b - 1]])
    tok = tokenize(moves, st[a:b] - base, ln_[a:b], col[a:b])
    gq = row_q[a:b]
    grow = np.where(gq < 0, pidx[a:b] * 2 + col[a:b], -1)
    for f, m in to_rows(tok, grow, NP * 2).items():
        gal[f] = gal[f] + m
    for f, m in to_rows(tok, gq, NQ).items():
        qry[f] = qry[f] + m
    if a % 200_000 == 0:
        print(f"  {b:,} games [{time.time()-t0:.0f}s]", flush=True)

# test questions
tg = [(qi, g) for qi, (_, _, gs, _) in enumerate(tests) for g in gs]
tl = np.array([len(g) for _, g in tg])
tmoves = np.concatenate([g for _, g in tg])
tstarts = np.concatenate([[0], np.cumsum(tl)[:-1]])
t_col = np.array([int(c == "W") for _, c, _, _ in tests])
tpar = t_col[[qi for qi, _ in tg]]
tst = to_rows(tokenize(tmoves, tstarts, tl, tpar), np.array([qi for qi, _ in tg]), len(tests))
print(f"features done [{time.time()-t0:.0f}s]", flush=True)


def nb_scores(Qf, Gf):
    """Task1 matcher 'nb': mean log P(token | candidate), unseen-in-gallery tokens dropped."""
    seen = np.asarray(Gf.sum(0)).ravel() > 0
    Qf = Qf @ sp.diags(seen.astype(np.float32))
    V = seen.sum()
    L = Gf.tocsr(copy=True).astype(np.float64)
    L.data = np.log1p(L.data / ALPHA)
    tot = np.asarray(Gf.sum(1)).ravel()
    ntok = np.asarray(Qf.sum(1)).ravel()
    S = (Qf @ L.T).toarray() + ntok[:, None] * (np.log(ALPHA) - np.log(tot + ALPHA * V))[None, :]
    return S / np.maximum(ntok, 1)[:, None]


def zcomb(scores, weights, valid):
    tot = 0
    for f, w in weights.items():
        s = np.where(valid, scores[f], np.nan)
        s = (s - np.nanmean(s, 1, keepdims=True)) / (np.nanstd(s, 1, keepdims=True) + 1e-9)
        tot = tot + w * s
    return np.where(valid, tot, -np.inf)


def margins(S):
    o = np.sort(S, 1)[:, ::-1]
    fin = np.where(np.isfinite(S), S, np.nan)
    z1 = (o[:, 0] - np.nanmean(fin, 1)) / np.nanstd(fin, 1)
    return z1, o[:, 0] - o[:, 1]


def pct(a):
    return " ".join(f"{q}%={np.percentile(a, q):6.2f}" for q in (10, 25, 50, 75, 90))


# ---------------- B. player overlap ----------------
report = {}
for c in (0, 1):
    pass
gal_c = {f: gal[f][np.arange(NP) * 2 + 0] for f in FAM}, {f: gal[f][np.arange(NP) * 2 + 1] for f in FAM}
gtot = [np.asarray(gal_c[c]["op"].sum(1)).ravel() for c in (0, 1)]


def match(Qs, cols):
    """score each question against all training players of its colour -> (n x NP), -inf where invalid"""
    out = np.full((Qs["op"].shape[0], NP), -np.inf)
    for c in (0, 1):
        k = np.flatnonzero(cols == c)
        if len(k) == 0:
            continue
        sc = {f: nb_scores(Qs[f][k], gal_c[c][f]) for f in W_T1}
        valid = np.broadcast_to(gtot[c] > 0, (len(k), NP))
        out[k] = zcomb(sc, W_T1, valid)
    return out

Sq = match(qry, q_col)
z1_b, gap_b = margins(np.where(np.arange(NP)[None, :] == H[:, None], -np.inf, Sq))   # true player masked
z1_a, gap_a = margins(Sq)
top_a = Sq.argmax(1)
acc_a = (top_a == H).mean()
St = match(tst, t_col)
z1_t, gap_t = margins(St)
top_t = St.argmax(1)
print("\n=== B. player overlap (Task1 NB, weights op4 bg4 rs2 ln1 sf2, vs 8007 training players) ===")
print(f"(a) held-out games, true player in gallery: top-1 player acc {acc_a:.3f}")
print(f"    z(top1) {pct(z1_a)}\n    gap     {pct(gap_a)}")
print(f"(b) true player masked out:")
print(f"    z(top1) {pct(z1_b)}\n    gap     {pct(gap_b)}")
print(f"TEST (800 questions):")
print(f"    z(top1) {pct(z1_t)}\n    gap     {pct(gap_t)}")
thr = np.percentile(gap_b, 99)
print(f"test questions with gap above the 99th pct of (b) [{thr:.2f}]: {(gap_t > thr).sum()} / 800"
      f"   (a) above it: {(gap_a > thr).mean():.3f}")
# rank-copy scores
sc_a = task2_score(prank[top_a], q_rank)
Sb = np.where(np.arange(NP)[None, :] == H[:, None], -np.inf, Sq)
top_b = Sb.argmax(1)
sc_b = task2_score(prank[top_b], q_rank)
print(f"copy rank of top-1 player: (a) {sc_a:.4f}   (b, player unseen) {sc_b:.4f}")
for k in (5, 20, 50):
    o = np.argsort(-Sb, 1)[:, :k]
    pred = np.round(np.median(prank[o], 1)).astype(int)
    print(f"  (b) median rank of top-{k} style neighbours: {task2_score(pred, q_rank):.4f}")
print(f"test: distinct top-1 players {len(set(top_t))}; their ranks {np.bincount(prank[top_t], minlength=10).tolist()}")

# ---------------- C. NB with ranks as candidates ----------------
inH = np.zeros(NP, bool); inH[H] = True
G2 = sp.csr_matrix((np.ones((~inH).sum()), (prank[~inH], np.flatnonzero(~inH))), shape=(10, NP))
cls = [{f: G2 @ gal_c[c][f] for f in FAM} for c in (0, 1)]
famsets = {f: {f: 1} for f in FAM}
famsets.update({"task1 weights": W_T1, "all equal": {f: 1 for f in FAM},
                "style only (rs ln sf len)": {"rs": 1, "ln": 1, "sf": 1, "len": 1}})
print("\n=== C. Naive Bayes with the 10 ranks as candidates (held-out players never seen) ===")
print(f"reference: always predict 'A' -> {task2_score(np.full(NQ, 3), q_rank):.4f}; uniform truth here")
best = None
for name, w in famsets.items():
    S = np.zeros((NQ, 10))
    for c in (0, 1):
        k = np.flatnonzero(q_col == c)
        sc = {f: nb_scores(qry[f][k], cls[c][f]) for f in w}
        S[k] = zcomb(sc, w, np.ones((len(k), 10), bool))
    pred = S.argmax(1)
    s = task2_score(pred, q_rank)
    exact = (pred == q_rank).mean()
    print(f"  {name:28s} score {s:.4f}   exact {exact:.3f}")
print(f"\ntotal {time.time()-t0:.0f}s")
