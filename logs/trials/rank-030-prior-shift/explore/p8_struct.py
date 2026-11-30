import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
# ---- population (all 8007 training players, HD<=1 games)
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","player_id","color","level"], dtype={"player_id": str})
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid"); g = g[g.hd <= 1]
c = g.groupby(["player_id","color"]).size().unstack(fill_value=0)
lev = g.groupby("player_id")["level"].first().reindex(c.index).map({l: i for i, l in enumerate(LV)}).values
mx = np.maximum(c["B"].values, c["W"].values)
def dist(mask): return np.bincount(lev[mask], minlength=10) / mask.sum()
pop = {k: dist(mx >= k) for k in SZ}
bk = {5: dist((mx >= 5) & (mx < 10)), 10: dist((mx >= 10) & (mx < 15)), 15: dist((mx >= 15) & (mx < 20)), 20: dist(mx >= 20)}
frac = {k: ((mx >= k) & (mx < k+5)).sum() / (mx >= 5).sum() for k in (5, 10, 15)}; frac[20] = (mx >= 20).sum() / (mx >= 5).sum()
print("bucket shares among players with >=5:", {k: round(v, 3) for k, v in frac.items()})
def v2(P=800, Q=200):
    rem = {k: frac[k]*P for k in SZ}; out = {}
    for n in (20, 15, 10, 5):
        el = {k: rem[k] for k in SZ if k >= n}; tot = sum(el.values())
        take = {k: Q*v/tot for k, v in el.items()}
        out[n] = sum(take[k]*bk[k] for k in take) / Q
        for k in take: rem[k] -= take[k]
    return out
PR = {"uniform": {k: np.full(10, .1) for k in SZ}, "V1 pop*ge": pop, "V2 desc-fill": v2(), "V2 pool1600": v2(1600)}
for name in PR:
    print(name); [print("   n=%2d" % k, PR[name][k]*200, "kyu %.3f" % PR[name][k][:4].sum()) for k in SZ]
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), "priors.npz"), **{("%s|%d" % (h, k)): PR[h][k] for h in PR for k in SZ})
# ---- label-free test likelihoods
D = {sn: load(sn) for sn in ("dev", "calib")}; Tt = load_test()
W = {"calib": (0.59, 0.84), "dev": (0.52, 0.75), "both": (0.55, 0.79)}
def conf(k, w):
    C = np.full((10, 10), 0.25)
    for sn in ("dev", "calib"):
        d = D[sn]; an = decode(d["s"]*w[0] + d["a"]*w[1]); m = d["n"] == k
        np.add.at(C, (an[m], d["lab"][m]), 1)
    return C / C.sum(0, keepdims=True)
def meanpost(k, w):       # M[j, L] = mean posterior of level j given truth L
    M = np.zeros((10, 10)); cnt = np.zeros(10)
    for sn in ("dev", "calib"):
        d = D[sn]; p = np.exp(lsm(d["s"]*w[0] + d["a"]*w[1])); m = d["n"] == k
        np.add.at(M.T, d["lab"][m], p[m]); cnt += np.bincount(d["lab"][m], minlength=10)
    return M / cnt
zt = Tt["s"]*W["both"][0] + Tt["a"]*W["both"][1]; ans = decode(zt); pt = np.exp(lsm(zt))
print("\nlabel-free fit to the test set: hard-answer multinomial log-lik, and squared error of the mean posterior (x1e4)")
for name in PR:
    ll = 0; se = 0; per = []
    for k in SZ:
        m = Tt["n"] == k; cnt = np.bincount(ans[m], minlength=10)
        l = float(cnt @ np.log(conf(k, W["both"]) @ PR[name][k])); ll += l; per.append(l)
        se += float(((pt[m].mean(0) - meanpost(k, W["both"]) @ PR[name][k])**2).sum()) * 1e4
    print("   %-14s loglik %.1f (per size %s) | mean-posterior SSE %.2f" % (name, ll, np.round(per, 1), se))
# blend lambda between V1 and V2
for lam in (0, .25, .5, .75, 1.0):
    ll = sum(float(np.bincount(ans[Tt["n"] == k], minlength=10) @ np.log(conf(k, W["both"]) @ ((1-lam)*PR["V1 pop*ge"][k] + lam*PR["V2 desc-fill"][k]))) for k in SZ)
    print("   blend lam=%.2f loglik %.1f" % (lam, ll))
# ---- simulated gain on dev / calib (importance weights = truth prior; decode with assumed prior)
print("\nsimulated score on reweighted dev / calib: rows = TRUE mix, cols = prior used in decoding (uniform = current)")
for sn, wk in (("dev", "calib"), ("calib", "dev")):
    d = D[sn]; z = d["s"]*W[wk][0] + d["a"]*W[wk][1]
    print(" ", sn, "(weights fitted on %s); columns:" % wk, list(PR))
    for tname in PR:
        w = np.zeros(d["lab"].shape)
        for k in SZ: w[d["n"] == k] = PR[tname][k][d["lab"][d["n"] == k]]
        row = []
        for dname in PR:
            adj = np.zeros_like(z)
            for k in SZ: adj[d["n"] == k] = np.log(PR[dname][k] / 0.1)
            sc = score(decode(z + adj), d["lab"]); row.append((sc*w).sum() / w.sum())
        print("     truth %-14s" % tname, np.round(row, 4))
