import numpy as np, pandas as pd, sys
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","player_id","color","n_moves"])
emb = np.load(R+"data/sid/sid_all_d20/emb_train_own.npy", mmap_mode="r")
print(emb.shape, emb.dtype)
LV = ["D","C","B","A","1D","2D","3D","4D","5D","6D"]
lvi = {l:i for i,l in enumerate(LV)}
pid, inv = np.unique(g.player_id.values, return_inverse=True)
n = np.bincount(inv)
plev = np.zeros(len(pid), int); plev[inv] = g.level.map(lvi).values
E = np.asarray(emb, dtype=np.float32)
nz = np.abs(E).sum(1) > 0
print("nonzero rows", nz.mean())
mu = E[nz].mean(0)
C = np.zeros((len(pid), E.shape[1]), np.float32)
np.add.at(C, inv[nz], E[nz] - mu)
cnt = np.bincount(inv[nz], minlength=len(pid))
keep = cnt >= 30
C = C[keep] / cnt[keep, None]
C /= np.linalg.norm(C, axis=1, keepdims=True)
L = plev[keep]; N = cnt[keep]
S = C @ C.T
np.fill_diagonal(S, -1)
nn = S.argmax(1); top = S.max(1)
mutual = nn[nn] == np.arange(len(nn))
print("players", keep.sum(), "top sim quantiles", np.quantile(top, [0, .1, .5, .9, .99, 1]).round(3))
d = L[nn] - L
for lo, hi in [(-1,.3),(.3,.5),(.5,.6),(.6,.7),(.7,.8),(.8,.9),(.9,1.01)]:
    m = (top >= lo) & (top < hi)
    if m.sum() == 0: continue
    h = np.bincount(np.clip(np.abs(d[m]), 0, 9), minlength=10)
    print(f"sim [{lo},{hi}) n={m.sum():5d} mutual={mutual[m].mean():.2f} |dlevel| hist {h.tolist()}  P(|d|<=1)={(np.abs(d[m])<=1).mean():.2f}")
# null: random pair level diff
rng = np.random.default_rng(0)
r = rng.integers(0, len(L), len(L))
print("random pair P(|d|<=1)", (np.abs(L[r]-L) <= 1).mean().round(3), "P(d==0)", (L[r]==L).mean().round(3))
np.savez(sys.argv[1], S_top=top, nn=nn, L=L, N=N, pid=pid[keep])
