import numpy as np, pandas as pd, sys, os
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
sys.path.insert(0, R+"src")
import evalkit as ek
LV = ek.LEVELS
np.set_printoptions(linewidth=200, precision=3, suppress=True)
# ---------- test posterior of S018
st = np.load(R+"data/stack/test_qlogp_l1_ord_tau_full_20261110.npz")
ll = np.load(R+"data/oppid/all/LL_test_e2dp.npz")
qs = st["qid"]; o = {q:i for i,q in enumerate(ll["qid"])}
ix = np.array([o[q] for q in qs])
logit = st["logp"] + ll["LLa"][ix]
ans = ek.decode_expscore(logit)
sub = pd.read_csv(R+"logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv").set_index("question_id").pred_rank
print("reproduces S018:", (np.array(LV)[ans] == sub.reindex(qs).values).mean())
tg = pd.read_csv(R+"data/test_games.csv", usecols=["question_id","num_games","color"]).drop_duplicates("question_id").set_index("question_id")
nq = tg.num_games.reindex(qs).values; cq = tg.color.reindex(qs).values
# ---------- temperature on calib / dev
import stacker, oppid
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
def ce(lp, lab):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    return -np.take_along_axis(lp, lab[..., None], -1).mean()
for sn in ("calib", "dev"):
    lg, lab, n = load(sn)
    print(sn, "CE by T:", {T: round(float(ce(lg*T, lab)), 4) for T in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)})
    for k in (5, 10, 15, 20):
        m = n == k
        print("   n=%d best T" % k, min(((float(ce(lg[m]*T, lab[m])), T) for T in np.arange(0.4, 1.21, 0.05)))[1].round(2), "share of level per n:", np.bincount(lab[m], minlength=10).tolist())
# ---------- EM prior per size on test
def em_prior(lg, T, iters=200, alpha=0.0):
    p = np.exp(lg*T - np.logaddexp.reduce(lg*T, -1, keepdims=True))
    pi = np.full(10, 0.1)
    for _ in range(iters):
        w = p * pi; w /= w.sum(1, keepdims=True)
        pi = (w.sum(0) + alpha) / (len(p) + 10*alpha)
    return pi
T = 0.7
print("TEST EM prior per size (T=%.1f), x200 = expected questions per level" % T)
for k in (5, 10, 15, 20):
    m = nq == k
    print("  n=%2d" % k, (em_prior(logit[m], T)*200).round(1), "| answers", np.bincount(ans[m], minlength=10).tolist())
print("  all ", (em_prior(logit, T)*800).round(1))
for sp in ("pub", "pri"):
    m = np.array([q.startswith(sp) for q in qs])
    print("  %s " % sp, (em_prior(logit[m], T)*400).round(1))
# dev sanity: EM on dev draw sizes
lg, lab, n = load("dev")
print("DEV EM prior per size (should be ~uniform x)", )
for k in (5,10,15,20):
    m = n == k
    print("  n=%2d" % k, (em_prior(lg[m], T)*10).round(2), "true", (np.bincount(lab[m], minlength=10)/m.sum()*10).round(2))
# ---------- population availability
g = pd.read_csv(R+"data/train_games.csv", usecols=["gid","level","player_id","color"])
hd = pd.read_csv(R+"data/train_hd.csv"); g = g.merge(hd, on="gid"); g = g[g.hd <= 1]
c = g.groupby(["player_id","color"]).size().unstack(fill_value=0)
lev = g.groupby("player_id").level.first().reindex(c.index).map({l:i for i,l in enumerate(LV)}).values
nb, nw = c["B"].values, c["W"].values
mx = np.maximum(nb, nw)
print("players per level", np.bincount(lev, minlength=10).tolist())
for k in (5, 10, 15, 20):
    a = np.array([((mx >= k) & (lev == L)).mean() / (lev == L).mean() for L in range(10)])
    print("  P(max same-colour games >= %d | level)" % k, a.round(3))
np.savez(os.path.join(os.path.dirname(sys.argv[0]), "p1_pop.npz"), nb=nb, nw=nw, lev=lev)
