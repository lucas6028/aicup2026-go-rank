import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import minimize
np.set_printoptions(linewidth=220, precision=3, suppress=True)
D = {sn: load(sn) for sn in ("dev", "calib")}
def apply(par, d, mode):
    lg = d["s"] + d["a"]
    if mode == "T":      # one temperature
        return lg * par[0]
    if mode == "Tn":     # temperature per size
        T = np.ones(d["n"].shape)
        for i, k in enumerate(SZ): T[d["n"] == k] = par[i]
        return lg * T[..., None]
    if mode == "Tn+b":
        T = np.ones(d["n"].shape)
        for i, k in enumerate(SZ): T[d["n"] == k] = par[i]
        b = np.concatenate([par[4:13], [-par[4:13].sum()]])
        return lg * T[..., None] + b
    if mode == "ws,wa":  # separate weights stack / A
        return d["s"] * par[0] + d["a"] * par[1]
    if mode == "wsn,wan":
        ws = np.ones(d["n"].shape); wa = np.ones(d["n"].shape)
        for i, k in enumerate(SZ): ws[d["n"] == k] = par[i]; wa[d["n"] == k] = par[4+i]
        return d["s"] * ws[..., None] + d["a"] * wa[..., None]
    if mode == "wsn,wan+b":
        ws = np.ones(d["n"].shape); wa = np.ones(d["n"].shape)
        for i, k in enumerate(SZ): ws[d["n"] == k] = par[i]; wa[d["n"] == k] = par[4+i]
        b = np.concatenate([par[8:17], [-par[8:17].sum()]])
        return d["s"] * ws[..., None] + d["a"] * wa[..., None] + b
def ce(lp, lab): return float(-np.take_along_axis(lsm(lp), lab[..., None], -1).mean())
x0 = {"T": [1.], "Tn": [1.]*4, "Tn+b": [1.]*4 + [0.]*9, "ws,wa": [1., 1.], "wsn,wan": [1.]*8, "wsn,wan+b": [1.]*8 + [0.]*9}
for fit, ev in (("calib", "dev"), ("dev", "calib")):
    base = score(decode(D[ev]["s"] + D[ev]["a"]), D[ev]["lab"])
    print("fit on %s -> evaluate on %s | base score %.4f CE %.4f" % (fit, ev, base.mean(), ce(D[ev]["s"] + D[ev]["a"], D[ev]["lab"])))
    for mode in x0:
        r = minimize(lambda p: ce(apply(p, D[fit], mode), D[fit]["lab"]), x0[mode], method="L-BFGS-B")
        lp = apply(r.x, D[ev], mode); sc = score(decode(lp), D[ev]["lab"])
        print("   %-10s fitCE %.4f | eval CE %.4f score %.4f (paired %+.4f +- %.4f) | par %s" % (mode, r.fun, ce(lp, D[ev]["lab"]), sc.mean(), (sc-base).mean(), boot_se(sc-base, D[ev]["pid"]), np.round(r.x, 2)))
