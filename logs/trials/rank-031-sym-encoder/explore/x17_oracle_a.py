"""How far is direction A from its ceiling? ORACLE identities on calib (analysis only; calib and training labels).

A game that sits in two labelled players' files (same move hash h64, different owner) names the opponent exactly.
Oracle A = the pairing table rho and personal profiles with the true opponent at probability 1 for those games and no
evidence for the others. The profiles are built from all such exactly-named pairs, the target's own games taken out.
Compared on the calib draws 0-7 with the real direction A (fit e2dp, validation gallery) and with the stack.
The oracle uses a link the test does not have (test games are in no training file); it measures headroom only."""
import os, sys, json
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, evalkit as ek, stacker
from scipy.optimize import minimize
g, _ = oppid.load_train(); N = len(g)
h = pd.read_csv(os.path.join(oppid.DATA, 'train_games.csv'), usecols=['gid', 'h64'])
assert (h.gid.to_numpy() == np.arange(N)).all()
h64 = h.h64.to_numpy()
pid, players = g['player_id'].factorize(); y = g['y'].to_numpy(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy(); nm = g['n_moves'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hdv == 0, 0, np.where(hdv == 1, np.where(is_b, 1, 2), 3)); FLIP = np.array([0, 2, 1, 3])
# exact partner: same hash, same length, other colour, other owner; only hashes held by exactly two rows
o = np.argsort(h64, kind='stable'); hs = h64[o]
st = np.flatnonzero(np.r_[True, hs[1:] != hs[:-1]]); cnt = np.diff(np.r_[st, N])
two = st[cnt == 2]; a, b = o[two], o[two + 1]
okp = (pid[a] != pid[b]) & (is_b[a] != is_b[b]) & (nm[a] == nm[b])
a, b = a[okp], b[okp]
opp = np.full(N, -1); opp[a] = pid[b]; opp[b] = pid[a]
print('training rows %d | rows whose opponent is named exactly %d (%.3f) | hashes held by more than two rows %d' % (N, (opp >= 0).sum(), (opp >= 0).mean(), (cnt > 2).sum()), flush=True)
Pj = json.load(open('logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json')); rho = np.array(Pj['rho'])
fit = json.load(open('logs/trials/rank-024-loo-gallery-fpp/fit_e2dp.json')); kappa = fit['pp']['kappa']
rk = np.flatnonzero((opp >= 0) & (hdv <= 1)); who = opp[rk]; owner = pid[rk]
Npp = np.zeros((len(players), 4, 10))
np.add.at(Npp, (owner, cond[rk], plevel[who]), 1.0)          # owner's profile: levels of his named opponents
Pm = Npp.sum(0) + 0.5; Pm /= Pm.sum(1, keepdims=True); tab = rho * Pm[:, None, :]; tab = tab / tab.sum(2, keepdims=True)
emp = np.zeros((4, 10, 10)); np.add.at(emp, (np.repeat(np.arange(4), len(players)), np.tile(plevel, 4)), Npp.transpose(1, 0, 2).reshape(-1, 10))
pi0 = (emp + 5.0 * tab) / (emp.sum(2, keepdims=True) + 5.0)
d = stacker.calib_draws(R=200, seed=0); RR = 8
gids = np.asarray(d['gids'], np.int64); n = d['n'][:RR].ravel(); lab = d['label'][:RR].ravel(); pidq = d['pid'][:RR].ravel()
tot = int(n.sum()); gq = gids[:tot]; starts = np.concatenate([[0], np.cumsum(n)[:-1]])
qof = np.repeat(np.arange(len(n)), n)
pl_index = {p: i for i, p in enumerate(players)}
T_of_q = np.array([pl_index[p] for p in pidq])
assert (pid[gq] == T_of_q[qof]).all()
named = opp[gq] >= 0
print('calib question games: %d | opponent named exactly %.3f (per question mean %.3f; questions with none %.3f)' % (
    tot, named.mean(), (np.add.reduceat(named.astype(float), starts) / n).mean(), (np.add.reduceat(named.astype(float), starts) == 0).mean()), flush=True)
t_ar = np.arange(10)
# the target's games are removed from each named opponent's profile
key = owner.astype(np.int64) * 40000 + who.astype(np.int64) * 4 + cond[rk]
uk, uc = np.unique(key, return_counts=True); PAIRCNT = dict(zip(uk.tolist(), uc.tolist()))
LA = np.zeros((len(n), 10)); LA0 = np.zeros((len(n), 10))
for i in np.flatnonzero(named & (hdv[gq] <= 1)):
    r = gq[i]; G = opp[r]; c = cond[r]; cf = FLIP[c]; T = pid[r]; lg = plevel[G]
    base = rho.ravel()[c * 100 + lg + 10 * t_ar]
    Ng = Npp[G, cf].copy(); Ng[plevel[T]] -= PAIRCNT.get(int(G) * 40000 + int(T) * 4 + int(cf), 0); Ng = np.maximum(Ng, 0)
    p0 = pi0[cf, lg]
    rr = (Ng + kappa * p0) / ((Ng.sum() + kappa) * p0)
    LA[qof[i]] += np.log(base * rr); LA0[qof[i]] += np.log(base)
stk = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:RR].astype(np.float64).reshape(-1, 10)
stk = stk - np.logaddexp.reduce(stk, 1, keepdims=True)
Areal = np.load('data/oppid/val/LL_calib_e2dp.npz')['LLa'][:RR].reshape(-1, 10)
players_q = np.unique(pidq); pi = np.searchsorted(players_q, pidq)
half = (np.random.default_rng(0).permutation(len(players_q)) < len(players_q) // 2)[pi]
def ce(z, m):
    z = z - np.logaddexp.reduce(z, 1, keepdims=True); return -z[m, lab[m]].mean()
def boot(x, B=400):
    rng = np.random.default_rng(0); s = np.bincount(pi, weights=x, minlength=len(players_q)); c = np.bincount(pi, minlength=len(players_q)).astype(float)
    ix = rng.integers(0, len(players_q), (B, len(players_q))); return float((s[ix].sum(1) / c[ix].sum(1)).std())
def two(parts):
    out = np.zeros(len(lab))
    for m in (half, ~half):
        w = minimize(lambda p: ce(sum(pp * x for pp, x in zip(p, parts)), m), [1.0] * len(parts), method='Nelder-Mead').x
        z = sum(pp * x for pp, x in zip(w, parts)); out[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), lab[~m])
    return out
res = {'stack': two([stk]), 'real A alone': two([Areal]), 'oracle A alone (rho only)': two([LA0]), 'oracle A alone (rho + profiles)': two([LA]),
       'stack + real A': two([stk, Areal]), 'stack + oracle A': two([stk, LA]), 'stack + real A + oracle A': two([stk, Areal, LA])}
for k, v in res.items():
    print('%-34s %.4f +- %.4f' % (k, v.mean(), boot(v)), flush=True)
for k in (5, 10, 15, 20):
    m = n == k
    print('  n=%2d: stack + real A %.4f | stack + oracle A %.4f | all three %.4f' % (k, res['stack + real A'][m].mean(), res['stack + oracle A'][m].mean(), res['stack + real A + oracle A'][m].mean()))
