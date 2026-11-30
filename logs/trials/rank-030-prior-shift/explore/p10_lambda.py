import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "priors.npz"))
V1 = {k: z["V1 pop*ge|%d" % k] for k in SZ}
D = {sn: load(sn) for sn in ("dev", "calib")}; Tt = load_test()
W = {"calib": (0.59, 0.84), "dev": (0.52, 0.75), "both": (0.55, 0.79)}
LAMS = np.round(np.arange(0, 2.01, 0.25), 2)
def prior(lam, k):
    p = V1[k]**lam; return p / p.sum()
def conf(sets, w, k):
    C = np.full((10, 10), 0.25)
    for sn in sets:
        d = D[sn]; an = decode(d["s"]*w[0] + d["a"]*w[1]); m = d["n"] == k
        np.add.at(C, (an[m], d["lab"][m]), 1)
    return C / C.sum(0, keepdims=True)
def lam_hat(zq, nq, C):
    """label-free: lambda maximising the multinomial likelihood of the uniform-prior answers"""
    an = decode(zq); ll = []
    for lam in LAMS:
        ll.append(sum(float(np.bincount(an[nq == k], minlength=10) @ np.log(C[k] @ prior(lam, k))) for k in SZ))
    ll = np.array(ll); return LAMS[ll.argmax()], ll - ll[0]
def dec_with(zq, nq, lam):
    adj = np.zeros_like(zq)
    for k in SZ: adj[nq == k] = np.log(prior(lam, k) / 0.1)
    return decode(zq + adj)
# ---- test
Cb = {k: conf(("dev", "calib"), W["both"], k) for k in SZ}
zt = Tt["s"]*W["both"][0] + Tt["a"]*W["both"][1]
lh, prof = lam_hat(zt, Tt["n"], Cb)
print("TEST lambda-hat %.2f | loglik gain over lambda=0 by lambda %s" % (lh, dict(zip(LAMS.tolist(), np.round(prof, 1).tolist()))))
for sp in ("pub", "pri"):
    m = np.array([q.startswith(sp) for q in Tt["qid"]]); l2, pr2 = lam_hat(zt[m], Tt["n"][m], Cb)
    print("   %s only: lambda-hat %.2f, profile %s" % (sp, l2, np.round(pr2, 1).tolist()))
base = decode(Tt["s"] + Tt["a"]); a0 = decode(zt); a1 = dec_with(zt, Tt["n"], 1.0); ah = dec_with(zt, Tt["n"], lh)
pub = np.array([q.startswith("pub") for q in Tt["qid"]])
print("   answers changed vs S018: weights only %d (public %d) | weights + lambda=1: %d (public %d) | + lambda-hat: %d (public %d)" % ((a0 != base).sum(), (a0 != base)[pub].sum(), (a1 != base).sum(), (a1 != base)[pub].sum(), (ah != base).sum(), (ah != base)[pub].sum()))
print("   answers per level: S018", np.bincount(base, minlength=10).tolist(), "| weights", np.bincount(a0, minlength=10).tolist(), "| +lam1", np.bincount(a1, minlength=10).tolist())
# ---- balanced draws: does the rule stay at lambda = 0?
for sn, other in (("dev", "calib"), ("calib", "dev")):
    d = D[sn]; w = W[other]; C = {k: conf((other,), w, k) for k in SZ}
    zz = d["s"]*w[0] + d["a"]*w[1]; lhs = []; sc0 = []; sch = []; sc1 = []
    for r in range(8):
        l, _ = lam_hat(zz[r], d["n"][r], C); lhs.append(l)
        sc0.append(score(decode(zz[r]), d["lab"][r]).mean()); sch.append(score(dec_with(zz[r], d["n"][r], l), d["lab"][r]).mean()); sc1.append(score(dec_with(zz[r], d["n"][r], 1.0), d["lab"][r]).mean())
    print("%s balanced draws (weights+confusion from %s): lambda-hat per draw %s | score lambda=0 %.4f, rule %.4f, lambda=1 %.4f" % (sn, other, lhs, np.mean(sc0), np.mean(sch), np.mean(sc1)))
# ---- simulated test-like sets from dev: 800 questions, 200 per size, level mix V1^lam_true
rng = np.random.default_rng(0)
for sn, other in (("dev", "calib"), ("calib", "dev")):
    d = D[sn]; w = W[other]; C = {k: conf((other,), w, k) for k in SZ}
    zz = (d["s"]*w[0] + d["a"]*w[1]).reshape(-1, 10); lab = d["lab"].ravel(); nn = d["n"].ravel()
    for lam_true in (0.0, 1.0, 1.5):
        res = []
        for rep in range(200):
            ix = []
            for k in SZ:
                cand = np.flatnonzero(nn == k); pw = prior(lam_true, k)[lab[cand]]; ix.append(rng.choice(cand, 200, p=pw/pw.sum()))
            ix = np.concatenate(ix); l, _ = lam_hat(zz[ix], nn[ix], C)
            res.append((l, score(decode(zz[ix]), lab[ix]).mean(), score(dec_with(zz[ix], nn[ix], l), lab[ix]).mean(), score(dec_with(zz[ix], nn[ix], lam_true), lab[ix]).mean(), score(dec_with(zz[ix], nn[ix], 1.0), lab[ix]).mean()))
        res = np.array(res)
        print("  sim from %s, true lambda %.1f: lambda-hat mean %.2f sd %.2f | uniform decode %.4f | rule %.4f (%+.4f) | oracle lambda %.4f | fixed lambda=1 %.4f" % (sn, lam_true, res[:, 0].mean(), res[:, 0].std(), res[:, 1].mean(), res[:, 2].mean(), (res[:, 2]-res[:, 1]).mean(), res[:, 3].mean(), res[:, 4].mean()))
