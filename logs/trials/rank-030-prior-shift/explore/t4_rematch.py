import numpy as np, pandas as pd
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
def stat(groups, top, p, emb, name):
    # groups: list of arrays of local indices
    res = {}
    for n in (5,10,15,20):
        same = tot = 0; hs = 0; ht = 0; qs_with = 0; nq = 0
        for gidx in groups:
            if len(gidx) != n: continue
            nq += 1
            t = top[gidx]; pp = p[gidx] >= 0.5
            c = np.flatnonzero(pp)
            k = len(c)
            if k >= 2:
                tt = t[c]
                eq = (tt[:, None] == tt[None, :]); np.fill_diagonal(eq, False)
                same += eq.sum() // 2; tot += k * (k - 1) // 2
                qs_with += eq.any()
            e = emb[gidx].astype(np.float32); e /= np.linalg.norm(e, axis=1, keepdims=True)
            s = e @ e.T; iu = np.triu_indices(len(gidx), 1)
            hs += (s[iu] > 0.75).sum(); ht += len(iu[0])
        res[n] = (nq, same, tot, same / max(tot, 1), qs_with / max(nq, 1), hs / max(ht, 1))
    print(name)
    for n, r in res.items(): print("  n=%d questions %d | confident pairs same-top %d / %d = %.4f | questions with a repeat %.3f | opp-emb cos>0.75 pair share %.4f" % ((n,) + r))
# test
z = np.load(R+"data/oppid/all/idc_lab_test_e2dp.npz")
tg = pd.read_csv(R+"data/test_games.csv", usecols=["gid","question_id"])
assert (z["rows"] - 1000000 == tg.gid.values).all()
top = z["idx"][:, 0]; p = np.exp(z["val"][:, 0])
emb = np.load(R+"data/sid/sid_all_d20/emb_test_opp.npy")
mu = np.load(R+"data/sid/sid_all_d20/emb_train_opp.npy", mmap_mode="r")[:50000].astype(np.float32).mean(0)
groups = [v.values for _, v in tg.groupby("question_id").gid]
stat(groups, top, p, emb.astype(np.float32) - mu, "TEST (all gallery)")
print("  share p>=0.5:", (p >= .5).mean().round(3))
# dev
z = np.load(R+"data/oppid/xdev/idc_lab_dev_e2dp.npz")
rows = z["rows"]; top = z["idx"][:, 0]; p = np.exp(z["val"][:, 0])
loc = {g: i for i, g in enumerate(rows)}
E = np.load(R+"data/sid/sid_xdev_d20/emb_train_opp.npy", mmap_mode="r")
mu2 = E[:50000].astype(np.float32).mean(0)
emb = E[rows].astype(np.float32) - mu2
d = np.load(R+"data/draws_dev_core_200_0.npz")
groups = []
for r in range(8):
    g = d["gids"][d["goff"][r]:d["goff"][r+1]]; n = d["n"][r]; off = np.concatenate([[0], np.cumsum(n)])
    for i in range(len(n)):
        groups.append(np.array([loc[x] for x in g[off[i]:off[i+1]]]))
stat(groups, top, p, emb, "DEV draws 0-7 (xdev gallery)")
print("  share p>=0.5:", (p >= .5).mean().round(3))
