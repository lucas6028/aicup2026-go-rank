"""Probe (dev only, cross-fitted over dev players): would member-level weights next to direction A beat one weight for the
whole stack? Uses the single-member out-of-fold stacks on dev. Analysis only; reads dev labels."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.optimize import minimize
np.set_printoptions(linewidth=220, precision=3, suppress=True)
d = load("dev"); lab, n, pidq = d["lab"], d["n"], d["pid"]
MEM = ["cnn", "humansl", "engine8", "permove", "permove_opp", "hand", "spread8"]
M = {}
for m in MEM:
    f = os.path.join(stacker.STACK, "oof_ord_tau__%s.npz" % m)
    M[m] = lsm(np.load(f)["oof"][:8].astype(np.float64))
    print("%-12s alone: score %.4f" % (m, score(decode(M[m]), lab).mean()))
full, A = d["s"], d["a"]
print("full stack alone %.4f | A alone %.4f | stack + A %.4f" % (score(decode(full), lab).mean(), score(decode(A), lab).mean(), score(decode(full + A), lab).mean()))
players = np.unique(pidq); rng = np.random.default_rng(0); fold_of = dict(zip(players, rng.integers(0, 5, len(players))))
fold = np.vectorize(fold_of.get)(pidq)
def ce(z, m): return float(-np.take_along_axis(lsm(z[m]), lab[m][..., None], -1).mean())
def run(name, feats, x0, l2=0.0):
    F = np.stack(feats, 0)        # [k, R, Q, 10]
    out = np.zeros(lab.shape); ws = []
    for f in range(5):
        tr, te = fold != f, fold == f
        obj = lambda w: ce(np.tensordot(w, F, 1), tr) + l2 * float(((w - np.array(x0))**2).sum())
        r = minimize(obj, x0, method="L-BFGS-B"); ws.append(r.x)
        z = np.tensordot(r.x, F, 1); out[te] = score(decode(z), lab)[te]
    w = np.mean(ws, 0)
    print("%-44s cross-fitted dev score %.4f | mean weights %s" % (name, out.mean(), np.round(w, 2)))
    return out
base = run("2 weights: full stack, A", [full, A], [1., 1.])
o1 = run("members (7) + A", [M[m] for m in MEM] + [A], [0.3]*7 + [1.])
o2 = run("full stack + A + permove_opp (corrective)", [full, A, M["permove_opp"]], [1., 1., 0.])
o3 = run("full stack + A + each member (corrective)", [full, A] + [M[m] for m in MEM], [1., 1.] + [0.]*7)
o4 = run("members without permove_opp + A", [M[m] for m in MEM if m != "permove_opp"] + [A], [0.3]*6 + [1.])
for nm, o in (("members + A", o1), ("stack + A + opp", o2), ("stack + A + all", o3), ("members w/o opp + A", o4)):
    print("  %-22s paired to 2 weights %+.4f +- %.4f" % (nm, (o - base).mean(), boot_se(o - base, pidq)))
