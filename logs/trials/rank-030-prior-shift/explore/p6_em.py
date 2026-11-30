import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import minimize
np.set_printoptions(linewidth=220, precision=2, suppress=True)
D = {sn: load(sn) for sn in ("dev", "calib")}; Tt = load_test()
def ce(lp, lab): return float(-np.take_along_axis(lsm(lp), lab[..., None], -1).mean())
def fitw(sets):
    f = lambda p: np.mean([ce(D[s]["s"]*p[0] + D[s]["a"]*p[1], D[s]["lab"]) for s in sets])
    return minimize(f, [1., 1.], method="L-BFGS-B").x
W = {"calib": fitw(["calib"]), "dev": fitw(["dev"]), "both": fitw(["calib", "dev"])}
print("weights (stack, A):", {k: np.round(v, 3) for k, v in W.items()})
def em(z, alpha=0.0, base=None, iters=500):
    p = np.exp(lsm(z)); pi = np.full(10, .1); base = np.full(10, .1) if base is None else base
    for _ in range(iters):
        r = p * pi; r /= r.sum(1, keepdims=True)
        pi = (r.sum(0) + alpha*base) / (len(p) + alpha)
    return pi
# EM bias on labelled sets (true mix known)
for sn, wk in (("dev", "calib"), ("calib", "dev")):
    d = D[sn]; z = d["s"]*W[wk][0] + d["a"]*W[wk][1]
    print("EM on %s (weights from %s), ratio estimated/true per level:" % (sn, wk))
    for k in SZ:
        m = d["n"] == k
        tr = np.bincount(d["lab"][m], minlength=10) / m.sum()
        print("   n=%2d" % k, em(z[m]) / tr)
    tr = np.bincount(d["lab"].ravel(), minlength=10) / d["lab"].size
    print("   all ", em(z.reshape(-1, 10)) / tr)
# reference bias from dev+calib pooled with 'both' weights
zt = Tt["s"]*W["both"][0] + Tt["a"]*W["both"][1]
ref = {}
for k in SZ + ("all",):
    zs, labs = [], []
    for sn in ("dev", "calib"):
        d = D[sn]; z = d["s"]*W["both"][0] + d["a"]*W["both"][1]
        m = (d["n"] == k) if k != "all" else np.ones(d["n"].shape, bool)
        zs.append(z[m]); labs.append(d["lab"][m])
    zs = np.concatenate(zs); labs = np.concatenate(labs)
    ref[k] = em(zs) / (np.bincount(labs, minlength=10) / len(labs))
print("TEST EM (weights both), raw x200 and debiased x200")
tot = np.zeros(10)
for k in SZ:
    m = Tt["n"] == k
    raw = em(zt[m]); deb = raw / ref[k]; deb /= deb.sum(); tot += deb*200
    print("   n=%2d raw" % k, raw*200, "| debiased", deb*200, "| kyu %.2f" % deb[:4].sum())
raw = em(zt); deb = raw / ref["all"]; deb /= deb.sum()
print("   all  raw", raw*800, "| debiased", deb*800, "| kyu %.2f" % deb[:4].sum())
print("   sum of per-size debiased:", tot)
for sp in ("pub", "pri"):
    m = np.array([q.startswith(sp) for q in Tt["qid"]])
    raw = em(zt[m]); deb = raw / ref["all"]; deb /= deb.sum()
    print("   %s debiased x400" % sp, deb*400, "| kyu %.2f" % deb[:4].sum())
m = Tt["n"] < 20
raw = em(zt[m]); r2 = np.mean([ref[k] for k in (5, 10, 15)], 0); deb = raw / r2; deb /= deb.sum()
print("   n<=15 pooled debiased x600", deb*600, "| kyu %.2f" % deb[:4].sum())
