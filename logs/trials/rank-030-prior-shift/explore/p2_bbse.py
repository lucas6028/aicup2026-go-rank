import numpy as np, pandas as pd, sys, os
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
sys.path.insert(0, R+"src")
import evalkit as ek, stacker, oppid
from scipy.optimize import nnls
LV = ek.LEVELS
np.set_printoptions(linewidth=220, precision=2, suppress=True)
st = np.load(R+"data/stack/test_qlogp_l1_ord_tau_full_20261110.npz")
ll = np.load(R+"data/oppid/all/LL_test_e2dp.npz")
qs = st["qid"]; o = {q:i for i,q in enumerate(ll["qid"])}
logit_t = st["logp"] + ll["LLa"][np.array([o[q] for q in qs])]
tg = pd.read_csv(R+"data/test_games.csv", usecols=["question_id","num_games","color"]).drop_duplicates("question_id").set_index("question_id")
nq = tg.num_games.reindex(qs).values
ans_t = ek.decode_expscore(logit_t)
def load(setname):
    if setname == "dev":
        d = ek.make_draws('dev', R=200)
        s = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:8]
        a = np.load(R+"data/oppid/xdev/LL_dev_e2dp.npz")["LLa"][:8]
    else:
        d = stacker.calib_draws(R=200, seed=0)
        s = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:8]
        a = np.load(R+"data/oppid/val/LL_calib_e2dp.npz")["LLa"][:8]
    s = s - np.logaddexp.reduce(s, -1, keepdims=True)
    return s + a, d['label'][:8], d['n'][:8]
conf = {}
for sn in ("dev", "calib"):
    lg, lab, n = load(sn)
    an = np.stack([ek.decode_expscore(lg[r]) for r in range(8)])
    for k in (5, 10, 15, 20):
        m = n == k
        C = np.zeros((10, 10))
        np.add.at(C, (an[m], lab[m]), 1)
        conf[(sn, k)] = C
        print(sn, "n=%d" % k, "answers per level if truth uniform (x of 20):", (C / C.sum(0, keepdims=True)).sum(1).round(2)*2, "| acc", (np.trace(C)/C.sum()).round(3))
print()
for k in (5, 10, 15, 20):
    C = conf[("dev", k)] + conf[("calib", k)]
    Cn = C / C.sum(0, keepdims=True)         # P(answer | truth)
    q = np.bincount(ans_t[nq == k], minlength=10).astype(float)
    pi, res = nnls(Cn, q)
    # ridge toward uniform
    lam = 0.3
    A = np.vstack([Cn, lam*np.eye(10)]); b = np.concatenate([q, lam*np.full(10, q.sum()/10)])
    pi2, _ = nnls(A, b)
    print("n=%2d test answers" % k, q.astype(int).tolist())
    print("      BBSE pi (x200)      ", pi.round(1), "sum", pi.sum().round(1))
    print("      BBSE ridge          ", pi2.round(1))
C = sum(conf[("dev", k)] + conf[("calib", k)] for k in (5, 10, 15))
Cn = C / C.sum(0, keepdims=True); q = np.bincount(ans_t[nq < 20], minlength=10).astype(float)
print("n=5..15 pooled answers", q.astype(int).tolist(), "BBSE", nnls(Cn, q)[0].round(1))
C = sum(conf[("dev", k)] + conf[("calib", k)] for k in (5, 10, 15, 20))
Cn = C / C.sum(0, keepdims=True); q = np.bincount(ans_t, minlength=10).astype(float)
print("all pooled answers", q.astype(int).tolist(), "BBSE", nnls(Cn, q)[0].round(1))
# population availability
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","player_id","color"])
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid"); g = g[g.hd <= 1]
c = g.groupby(["player_id","color"]).size().unstack(fill_value=0)
lev = g.groupby("player_id")["level"].first().reindex(c.index).map({l:i for i,l in enumerate(LV)}).values
nb, nw = c["B"].values, c["W"].values
mx = np.maximum(nb, nw)
print("players per level (HD<=1 games)", np.bincount(lev, minlength=10).tolist())
for k in (5, 10, 15, 20):
    a = np.array([(mx[lev == L] >= k).mean() for L in range(10)])
    print("  P(max same-colour games >= %2d | level)" % k, a.round(3))
# scheme: each player's feasible sizes; 'exclusive bucket' share: P(k <= mx < k+5)
for k in (5, 10, 15):
    a = np.array([((mx[lev == L] >= k) & (mx[lev == L] < k+5)).mean() for L in range(10)])
    print("  P(%2d <= max < %2d | level)" % (k, k+5), a.round(3))
np.savez(S if False else os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), "p1_pop.npz"), nb=nb, nw=nw, lev=lev)
