"""Label-free check: do test questions share players?

Signature of a question = IDF-weighted bag of opening tokens of the target's own moves.
Calibrate on training players (same player, disjoint games vs different players), then compare
the nearest-neighbour similarity distribution of the 800 test questions with a null of distinct players.
"""
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp

D = r"C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data"
rng = np.random.default_rng(0)
NPLY_POS = 12      # (ply, point) tokens for own moves in the first NPLY_POS plies
NPLY_RESP = 40     # (opp prev point, own point) tokens in the first NPLY_RESP plies

tm = np.load(D + r"\train_moves.npy", mmap_mode="r")
tg = pd.read_csv(D + r"\train_games.csv", usecols=["gid", "level", "player_id", "color", "n_moves", "start"])
hd = pd.read_csv(D + r"\train_hd.csv")
tg = tg.merge(hd, on="gid", how="left")
xm = np.load(D + r"\test_moves.npy", mmap_mode="r")
xg = pd.read_csv(D + r"\test_games.csv", usecols=["gid", "question_id", "test_split", "num_games", "color", "n_moves", "start", "hd"])


def game_tokens(moves, start, color):
    m = np.asarray(moves[start:start + NPLY_RESP]).astype(np.int64)
    own0 = 0 if color == "B" else 1
    toks = []
    for i in range(own0, len(m), 2):
        if i < NPLY_POS:
            toks.append(i * 362 + m[i])
        if i >= 1:
            toks.append(NPLY_POS * 362 + m[i - 1] * 362 + m[i])
    return toks


NTOK = NPLY_POS * 362 + 362 * 362


def qmatrix(questions, moves, starts, colors):
    """questions: list of lists of game row indices -> sparse [Q, NTOK], mean indicator over games."""
    rows, cols, vals = [], [], []
    for qi, gl in enumerate(questions):
        w = 1.0 / len(gl)
        for g in gl:
            t = set(game_tokens(moves, starts[g], colors[g]))
            rows.extend([qi] * len(t)); cols.extend(t); vals.extend([w] * len(t))
    return sp.csr_matrix((vals, (rows, cols)), shape=(len(questions), NTOK))


def normalise(M, idf):
    M = M.multiply(idf).tocsr()
    n = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-12
    return sp.diags(1 / n) @ M


# ---- training questions: two disjoint questions per player (A, B), same colour, HD<=1, test-like size
sizes = xg.drop_duplicates("question_id")["num_games"].to_numpy()
tg1 = tg[tg["hd"] <= 1]
grp = tg1.groupby(["player_id", "color"]).indices
keys = [k for k, v in grp.items() if len(v) >= 40]
rng.shuffle(keys)
seen, pick = set(), []
for k in keys:
    if k[0] in seen:
        continue
    seen.add(k[0]); pick.append(k)
    if len(pick) >= 1600:
        break
idx_all = tg1.index.to_numpy()
starts_tr = tg["start"].to_numpy(); colors_tr = tg["color"].to_numpy()
qa, qb, lev, col = [], [], [], []
for k in pick:
    rows = idx_all[grp[k]]
    na, nb = rng.choice(sizes), rng.choice(sizes)
    p = rng.permutation(rows)
    qa.append(list(p[:na])); qb.append(list(p[na:na + nb]))
    lev.append(tg.at[rows[0], "level"]); col.append(k[1])
lev = np.array(lev); col = np.array(col)
print("train players used", len(pick), "levels", dict(zip(*np.unique(lev, return_counts=True))))

MA = qmatrix(qa, tm, starts_tr, colors_tr)
MB = qmatrix(qb, tm, starts_tr, colors_tr)

# ---- test questions
qids = xg["question_id"].drop_duplicates().to_numpy()
qrows = xg.groupby("question_id", sort=False).indices
starts_x = xg["start"].to_numpy(); colors_x = xg["color"].to_numpy()
qx = [list(qrows[q]) for q in qids]
colx = np.array([colors_x[g[0]] for g in qx])
MX = qmatrix(qx, xm, starts_x, colors_x)

# idf from training question set A (document = question)
df = np.asarray((MA > 0).sum(0)).ravel()
idf = np.log((MA.shape[0] + 1) / (df + 1)) + 1.0
A = normalise(MA, idf); B = normalise(MB, idf); X = normalise(MX, idf)


def nn_stats(S, colv, name, exclude_diag=True):
    S = S.copy()
    same_col = colv[:, None] == colv[None, :]
    S[~same_col] = -1
    if exclude_diag:
        np.fill_diagonal(S, -1)
    mx = S.max(1)
    q = np.quantile(mx, [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    print(f"{name:34s} NN-sim quantiles 5/25/50/75/90/95/99/100: " + " ".join(f"{v:.3f}" for v in q))
    return mx


# same-player similarity vs best different-player similarity (retrieval among 1600 players)
SAB = (A @ B.T).toarray()
same = np.diag(SAB)
print("same player sim quantiles 5/25/50/75/95:", np.round(np.quantile(same, [.05, .25, .5, .75, .95]), 3))
S2 = SAB.copy(); S2[col[:, None] != col[None, :]] = -1
rank1 = (S2.argmax(1) == np.arange(len(same))).mean()
print(f"retrieval top-1 (A -> B among {len(same)} players, same colour): {rank1:.3f}")

# null: 800 distinct players, one question each (use A for the first 800)
n0 = 800
SAA = (A[:n0] @ A[:n0].T).toarray()
null_mx = nn_stats(SAA, col[:n0], "null: 800 distinct train players")
# positive control: 400 players, each contributes 2 questions (A and B)
C = sp.vstack([A[:400], B[:400]])
SCC = (C @ C.T).toarray()
pos_mx = nn_stats(SCC, np.concatenate([col[:400], col[:400]]), "control: 400 players x 2 questions")
# test
SXX = (X @ X.T).toarray()
test_mx = nn_stats(SXX, colx, "TEST: 800 questions")
# test vs train (are test players train players? known: no)
SXA = (X @ sp.vstack([A, B]).T).toarray()
colAB = np.concatenate([col, col])
SXA[colx[:, None] != colAB[None, :]] = -1
print("test -> train(3200 q) NN-sim quantiles 50/90/99/100:", np.round(np.quantile(SXA.max(1), [.5, .9, .99, 1.0]), 3))
# public vs private split of the NN
split = np.array([q[:3] for q in qids])
S = SXX.copy(); S[colx[:, None] != colx[None, :]] = -1; np.fill_diagonal(S, -1)
nn = S.argmax(1)
thr = np.quantile(null_mx, 0.99)
hi = test_mx > thr
print(f"threshold (99% of null) {thr:.3f}: test questions above = {hi.sum()} / 800 (null expects ~8); control above = {(pos_mx > thr).sum()} / 800")
print("of the high test pairs: NN in the same split:", (split[hi] == split[nn[hi]]).sum(), "other split:", (split[hi] != split[nn[hi]]).sum())
order = np.argsort(-test_mx)[:15]
for i in order:
    print(f"  {qids[i]} n={len(qx[i])} {colx[i]}  <->  {qids[nn[i]]} n={len(qx[nn[i]])}  sim={test_mx[i]:.3f}")
np.savez(sys.argv[1] if len(sys.argv) > 1 else "same_player_check.npz", test_mx=test_mx, null_mx=null_mx, pos_mx=pos_mx, same=same)
