import numpy as np, pandas as pd, sys, os
R = r"C:/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/"
sys.path.insert(0, R+"src")
import evalkit as ek, stacker, oppid
LV = ek.LEVELS
np.set_printoptions(linewidth=220, precision=3, suppress=True)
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
N = np.array([890, 815, 1046, 1576, 427, 605, 611, 637, 656, 706], float)
pop = N / N.sum()
av = {5: [.11,.14,.20,.23,.01,.04,.05,.07,.05,.04], 10: [.17,.19,.17,.15,.05,.08,.09,.12,.09,.11], 15: [.10,.10,.08,.07,.09,.13,.12,.11,.12,.12], 20: [.61,.56,.52,.43,.84,.74,.73,.68,.73,.72]}
ge = {5: [.99,.99,.96,.88,.99,.99,.99,1.,.99,.98], 10: [.88,.85,.77,.65,.98,.94,.94,.92,.94,.94], 15: [.71,.66,.6,.5,.93,.87,.85,.8,.85,.83], 20: [.61,.56,.52,.43,.84,.74,.73,.68,.73,.72]}
def norm(x): x = np.asarray(x, float); return x / x.sum()
priors = {
 "uniform": {k: np.full(10, .1) for k in (5,10,15,20)},
 "pop": {k: pop for k in (5,10,15,20)},
 "pop x avail>=n": {k: norm(N*np.array(ge[k])) for k in (5,10,15,20)},
 "pop x bucket": {k: norm(N*np.array(av[k])) for k in (5,10,15,20)},
}
S = 1/np.e
def expscore_decode(logp):       # logp [.., 10] log posterior
    p = np.exp(logp - np.logaddexp.reduce(logp, -1, keepdims=True))
    K = np.eye(10) + S*(np.eye(10, k=1) + np.eye(10, k=-1))
    return (p @ K).argmax(-1)
def score(ans, lab):
    d = np.abs(ans - lab); return np.where(d == 0, 1.0, np.where(d == 1, S, 0.0))
for sn in ("dev", "calib"):
    lg, lab, n = load(sn)
    print("=====", sn)
    for name, pr in priors.items():
        w = np.zeros(lab.shape); 
        for k in (5,10,15,20):
            m = n == k
            w[m] = pr[k][lab[m]] / 0.1
        base = score(expscore_decode(lg), lab)
        out = "%-16s base(uniform decode) %.4f |" % (name, (base*w).sum()/w.sum())
        for T in (1.0, 0.7):
            for gam in (0.5, 1.0):
                adj = np.zeros_like(lg)
                for k in (5,10,15,20):
                    adj[n == k] = gam*np.log(pr[k]/0.1)
                sc = score(expscore_decode(lg*T + adj), lab)
                out += " T=%.1f g=%.1f: %.4f" % (T, gam, (sc*w).sum()/w.sum())
        # per size with T=.7, g=1
        adj = np.zeros_like(lg)
        for k in (5,10,15,20): adj[n == k] = np.log(pr[k]/0.1)
        sc = score(expscore_decode(lg*0.7 + adj), lab)
        out += " | by n (base->corr): " + " ".join("%.3f->%.3f" % ((base*w)[n==k].sum()/w[n==k].sum(), (sc*w)[n==k].sum()/w[n==k].sum()) for k in (5,10,15,20))
        print(out)
