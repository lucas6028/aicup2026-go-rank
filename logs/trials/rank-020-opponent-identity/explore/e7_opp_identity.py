"""E7: are the opponents in the games labelled training players?

Single-game style matching (Naive Bayes over opening tokens) against a gallery of all labelled players.
  POS  : query = target side of a held-out game, true player in the gallery      (what a real hit looks like)
  NULL : same queries, true player masked                                         (best "style neighbour")
  OPP  : query = OPPONENT side of a game, target masked                            (the question)
Read-out: by decile of match margin, how often the top match's level is within +-1 of the target's level.
If opponents are labelled players, OPP should bend towards POS at high margin; if not, it follows NULL.
"""
import numpy as np, pandas as pd, scipy.sparse as sp, time
D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]
rng = np.random.default_rng(0)
K = 20            # own moves used
ALPHA = 0.1
t0 = time.time()
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color", "n_moves", "start"])
mv = np.load(D + r"\train_moves.npy", mmap_mode="r")
N = len(tg)
first = np.asarray(mv)[tg["start"].to_numpy()[:, None] + np.arange(2 * K + 2)[None, :]].astype(np.int32)   # [N, 42]
y = tg["level"].map({l: i for i, l in enumerate(LV)}).to_numpy()
pid, players = pd.factorize(tg["player_id"]); P = len(players)
plevel = np.zeros(P, int); plevel[pid] = y
is_b = (tg["color"] == "B").to_numpy()
print("loaded", N, "games", P, "players", round(time.time() - t0), "s")

V_OP, V_BG = K * 361, 361 * 361
V = V_OP + V_BG + 361


def side_tokens(rows, side_black):
    """tokens of the side playing black (or white) in games `rows` -> csr [len(rows), V] (counts)."""
    m = first[rows][:, (0 if side_black else 1)::2][:, :K + 1]          # own moves 0..K
    j = np.arange(K)[None, :]
    op = j * 361 + m[:, :K]
    bg = V_OP + m[:, :K] * 361 + m[:, 1:K + 1]
    ou = V_OP + V_BG + m[:, :K]
    cols = np.concatenate([op, bg, ou], 1)
    r = np.repeat(np.arange(len(rows)), cols.shape[1])
    return sp.csr_matrix((np.ones(cols.size, np.float32), (r, cols.ravel())), shape=(len(rows), V))


# gallery / held-out split of target-side games (20% held out as POS/NULL queries)
held = rng.random(N) < 0.2
res = {}
for side_black in [True, False]:
    cname = "B" if side_black else "W"
    gal_rows = np.where((is_b == side_black) & ~held)[0]
    G = side_tokens(gal_rows, side_black)
    A = sp.csr_matrix((np.ones(len(gal_rows), np.float32), (pid[gal_rows], np.arange(len(gal_rows)))), shape=(P, len(gal_rows)))
    C = (A @ G).tocsr()                                           # player x token counts
    ngames = np.asarray(A.sum(1)).ravel()
    ok = ngames >= 10                                             # gallery players with enough games of this colour
    L = C.copy(); L.data = np.log1p(L.data / ALPHA)
    # per-family normaliser: log(N_fam + alpha * V_fam); every game contributes K tokens per family
    norm = K * (np.log(K * ngames + ALPHA * V_OP + 1e-9) + np.log(K * ngames + ALPHA * V_BG + 1e-9) + np.log(K * ngames + ALPHA * 361 + 1e-9))
    LT = L.T.tocsr()

    def match(rows, q_side_black, mask_pid):
        Q = side_tokens(rows, q_side_black)
        out_top, out_margin = np.zeros(len(rows), int), np.zeros(len(rows), np.float32)
        for s in range(0, len(rows), 2000):
            S = (Q[s:s + 2000] @ LT).toarray() - norm[None, :]
            S[:, ~ok] = -1e9
            if mask_pid is not None:
                S[np.arange(S.shape[0]), mask_pid[s:s + 2000]] = -1e9
            top = S.argmax(1)
            Sv = np.where(S < -1e8, np.nan, S)
            mu, sd = np.nanmean(Sv, 1), np.nanstd(Sv, 1)
            out_top[s:s + 2000] = top; out_margin[s:s + 2000] = (S[np.arange(S.shape[0]), top] - mu) / sd
        return out_top, out_margin

    # POS / NULL: held-out target-side games of this colour, players in gallery
    q = np.where((is_b == side_black) & held & ok[pid])[0]
    q = rng.choice(q, 20000, replace=False)
    top, mar = match(q, side_black, None)
    res[("POS", cname)] = (pid[q], y[q], top, mar)
    top, mar = match(q, side_black, pid[q])
    res[("NULL", cname)] = (pid[q], y[q], top, mar)
    # OPP: games where the TARGET has the other colour; the opponent plays `side_black`
    q = np.where(is_b != side_black)[0]
    q = rng.choice(q, 40000, replace=False)
    top, mar = match(q, side_black, pid[q])
    res[("OPP", cname)] = (pid[q], y[q], top, mar)
    print("side", cname, "done", round(time.time() - t0), "s; gallery players", ok.sum())

print("\nkind side  top1-id   P(|dlevel|<=1) overall | by margin decile (low -> high)                              | top 1% margin: n, P(<=1), P(=0)")
edges = {}
for kind in ["POS", "NULL", "OPP"]:
    for cname in ["B", "W"]:
        qp, qy, top, mar = res[(kind, cname)]
        near = np.abs(plevel[top] - qy) <= 1
        exact = plevel[top] == qy
        hit = (top == qp).mean()
        dec = pd.qcut(mar, 10, labels=False)
        by = [near[dec == d].mean() for d in range(10)]
        t1 = mar >= np.quantile(mar, 0.99)
        print(f"{kind:4s} {cname}   {hit:.4f}   {near.mean():.3f}  | " + " ".join(f"{v:.2f}" for v in by) + f" | {t1.sum()} {near[t1].mean():.3f} {exact[t1].mean():.3f}  margin q50/q99 {np.quantile(mar, .5):.2f}/{np.quantile(mar, .99):.2f}")
# same absolute margin bins for all three kinds
print("\nP(|dlevel|<=1) by ABSOLUTE margin bin (z-score of the top match among gallery players):")
bins = [0, 4, 5, 6, 7, 8, 10, 100]
for kind in ["POS", "NULL", "OPP"]:
    qy = np.concatenate([res[(kind, c)][1] for c in "BW"]); top = np.concatenate([res[(kind, c)][2] for c in "BW"]); mar = np.concatenate([res[(kind, c)][3] for c in "BW"])
    qp = np.concatenate([res[(kind, c)][0] for c in "BW"])
    near = np.abs(plevel[top] - qy) <= 1
    b = np.digitize(mar, bins) - 1
    print(f"{kind:4s} " + " | ".join(f"[{bins[i]},{bins[i+1]}) n={np.sum(b == i):5d} near={near[b == i].mean() if np.sum(b == i) else float('nan'):.2f} id={(top == qp)[b == i].mean() if np.sum(b == i) else float('nan'):.2f}" for i in range(len(bins) - 1)))
np.savez(r"C:\Users\ttsh1\AppData\Local\Temp\claude\fa0709005029ac2c\07524bef-14bc-4be2-8598-48eac66c0aab\scratchpad\e7_res.npz",
         **{f"{k}_{c}_{n}": v for (k, c), vals in res.items() for n, v in zip(["qp", "qy", "top", "mar"], vals)})
