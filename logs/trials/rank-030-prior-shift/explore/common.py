import numpy as np, pandas as pd, sys, os
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
sys.path.insert(0, R+"src")
import evalkit as ek, stacker, oppid
LV = ek.LEVELS; SZ = (5, 10, 15, 20); INV_E = 1/np.e
KM = np.eye(10) + INV_E*(np.eye(10, k=1) + np.eye(10, k=-1))
def lsm(x): return x - np.logaddexp.reduce(x, -1, keepdims=True)
def decode(logp): return (np.exp(lsm(logp)) @ KM).argmax(-1)
def score(ans, lab):
    d = np.abs(ans - lab); return np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0))
def load(setname, R8=8):
    if setname == "dev":
        d = ek.make_draws('dev', R=200)
        s = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R8]
        a = np.load(R+"data/oppid/xdev/LL_dev_e2dp.npz")["LLa"][:R8]
    elif setname == "calib":
        d = stacker.calib_draws(R=200, seed=0)
        s = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R8]
        a = np.load(R+"data/oppid/val/LL_calib_e2dp.npz")["LLa"][:R8]
    return dict(s=lsm(s), a=a, lab=d['label'][:R8], n=d['n'][:R8], pid=d['pid'][:R8])
def load_test():
    st = np.load(R+"data/stack/test_qlogp_l1_ord_tau_full_20261110.npz")
    ll = np.load(R+"data/oppid/all/LL_test_e2dp.npz")
    qs = st["qid"]; o = {q: i for i, q in enumerate(ll["qid"])}
    ix = np.array([o[q] for q in qs])
    tg = pd.read_csv(R+"data/test_games.csv", usecols=["question_id", "num_games", "color"]).drop_duplicates("question_id").set_index("question_id")
    return dict(qid=qs, s=lsm(st["logp"]), a=ll["LLa"][ix], n=tg.num_games.reindex(qs).values, col=tg.color.reindex(qs).values)
def boot_se(x, pid, B=400, seed=0):
    players = np.unique(pid); rng = np.random.default_rng(seed)
    pi = np.searchsorted(players, pid)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players)); c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())
