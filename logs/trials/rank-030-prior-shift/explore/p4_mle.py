import numpy as np, pandas as pd, sys, os
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
sys.path.insert(0, R+"src")
import evalkit as ek, stacker, oppid
LV = ek.LEVELS
np.set_printoptions(linewidth=220, precision=1, suppress=True)
SZ = (5, 10, 15, 20)
st = np.load(R+"data/stack/test_qlogp_l1_ord_tau_full_20261110.npz")
ll = np.load(R+"data/oppid/all/LL_test_e2dp.npz")
qs = st["qid"]; o = {q:i for i,q in enumerate(ll["qid"])}
ixq = np.array([o[q] for q in qs])
tg = pd.read_csv(R+"data/test_games.csv", usecols=["question_id","num_games","color"]).drop_duplicates("question_id").set_index("question_id")
nq = tg.num_games.reindex(qs).values
pub = np.array([q.startswith("pub") for q in qs])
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
    return s, a, d['label'][:8], d['n'][:8]
D = {sn: load(sn) for sn in ("dev", "calib")}
def conf(kind, k, sets=("dev", "calib")):
    C = np.full((10, 10), 0.25)        # light smoothing
    for sn in sets:
        s, a, lab, n = D[sn]
        lg = s + a if kind == "full" else (s if kind == "stack" else a)
        an = np.stack([ek.decode_expscore(lg[r]) for r in range(8)])
        m = n == k
        np.add.at(C, (an[m], lab[m]), 1)
    return C / C.sum(0, keepdims=True)
def mle(cnt, C, iters=2000, alpha=0.0):
    pi = np.full(10, .1)
    for _ in range(iters):
        r = C * pi; r /= r.sum(1, keepdims=True)      # [k, L] responsibility
        pi = cnt @ r + alpha; pi /= pi.sum()
    return pi
def loglik(cnt, C, pi): return float(cnt @ np.log(C @ pi))
N = np.array([890, 815, 1046, 1576, 427, 605, 611, 637, 656, 706], float)
pop = N / N.sum()
av = {5: [.11,.14,.20,.23,.01,.04,.05,.07,.05,.04], 10: [.17,.19,.17,.15,.05,.08,.09,.12,.09,.11], 15: [.10,.10,.08,.07,.09,.13,.12,.11,.12,.12], 20: [.61,.56,.52,.43,.84,.74,.73,.68,.73,.72]}
ge = {5: [.99,.99,.96,.88,.99,.99,.99,1.,.99,.98], 10: [.88,.85,.77,.65,.98,.94,.94,.92,.94,.94], 15: [.71,.66,.6,.5,.93,.87,.85,.8,.85,.83], 20: [.61,.56,.52,.43,.84,.74,.73,.68,.73,.72]}
norm = lambda x: np.asarray(x, float) / np.sum(x)
H = {"uniform": {k: np.full(10, .1) for k in SZ}, "pop": {k: pop for k in SZ},
     "pop*ge": {k: norm(N*np.array(ge[k])) for k in SZ}, "pop*bucket": {k: norm(N*np.array(av[k])) for k in SZ},
     "pop*sqrt(bucket)": {k: norm(N*np.sqrt(np.array(av[k]))) for k in SZ}}
rng = np.random.default_rng(0)
for kind in ("full", "stack", "A"):
    lg = {"full": st["logp"] + ll["LLa"][ixq], "stack": st["logp"], "A": ll["LLa"][ixq]}[kind]
    ans = ek.decode_expscore(lg)
    print("================ predictor:", kind)
    tot = {h: 0.0 for h in H}; tot["MLE"] = 0.0; allpi = np.zeros(10)
    for k in SZ:
        C = conf(kind, k); m = nq == k
        cnt = np.bincount(ans[m], minlength=10).astype(float)
        pi = mle(cnt, C)
        bs = np.array([mle(np.bincount(rng.choice(ans[m], m.sum()), minlength=10).astype(float), C, 300) for _ in range(200)])
        allpi += pi*200
        print("n=%2d answers %s" % (k, cnt.astype(int).tolist()))
        print("     MLE pi x200 ", (pi*200), " kyu share %.2f +- %.2f" % (pi[:4].sum(), bs[:, :4].sum(1).std()))
        print("     boot SE     ", bs.std(0)*200)
        print("     pub / priv  ", mle(np.bincount(ans[m & pub], minlength=10).astype(float), C)*200, "/", mle(np.bincount(ans[m & ~pub], minlength=10).astype(float), C)*200)
        tot["MLE"] += loglik(cnt, C, pi)
        for h in H: tot[h] += loglik(cnt, C, H[h][k])
        print("     loglik: MLE %.1f | " % loglik(cnt, C, pi) + " | ".join("%s %.1f" % (h, loglik(cnt, C, H[h][k])) for h in H))
    print("TOTAL loglik:", {h: round(v, 1) for h, v in tot.items()})
    print("sum of per-size MLE (x800):", allpi, "| pop x800:", pop*800)
