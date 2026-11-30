"""Calib only: would weights (stack, A) per question size beat the two global weights of C6? 2-fold by player.
Reads calib labels. Direction A = fit e2dp (S019's). No prior rule (calib is balanced)."""
import os, sys
import numpy as np
from scipy.optimize import minimize
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import evalkit as ek, oppid, stacker
d = stacker.calib_draws(R=200, seed=0); RR = 8
n = d['n'][:RR].ravel(); lab = d['label'][:RR].ravel(); pidq = d['pid'][:RR].ravel()
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:RR].astype(np.float64).reshape(-1, 10); st -= np.logaddexp.reduce(st, 1, keepdims=True)
A = np.load('data/oppid/val/LL_calib_e2dp.npz')['LLa'][:RR].reshape(-1, 10)
players = np.unique(pidq); pi = np.searchsorted(players, pidq)
half = (np.random.default_rng(0).permutation(len(players)) < len(players) // 2)[pi]
def ce(z, m):
    z = z - np.logaddexp.reduce(z, 1, keepdims=True); return -z[m, lab[m]].mean()
def boot(x, B=400):
    rng = np.random.default_rng(0); s = np.bincount(pi, weights=x, minlength=len(players)); c = np.bincount(pi, minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players))); return float((s[ix].sum(1) / c[ix].sum(1)).std())
def fitw(m):
    return minimize(lambda p: ce(p[0] * st + p[1] * A, m), [0.5, 0.8], method='Nelder-Mead').x
g = np.zeros(len(lab)); s = np.zeros(len(lab)); spread = A.max(1) - A.min(1)
for m in (half, ~half):
    w = fitw(m); z = w[0] * st + w[1] * A; g[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), lab[~m])
    for k in (5, 10, 15, 20):
        mk = m & (n == k); w = fitw(mk); te = (~m) & (n == k)
        z = w[0] * st + w[1] * A; s[te] = ek.per_question_score(ek.decode_expscore(z[te]), lab[te])
        print('  half %d n=%2d weights (stack, A) = (%.3f, %.3f)' % (int(m[0]), k, w[0], w[1]))
print('global weights %.4f | per-size weights %.4f | paired %+.4f +- %.4f' % (g.mean(), s.mean(), (s - g).mean(), boot(s - g)))
# a third number: the weight of A scaled by n^a
t = np.zeros(len(lab))
for m in (half, ~half):
    w = minimize(lambda p: ce(p[0] * st + p[1] * (n[:, None] / 10.0) ** p[2] * A, m), [0.5, 0.8, 0.0], method='Nelder-Mead').x
    z = w[0] * st + w[1] * (n[:, None] / 10.0) ** w[2] * A; t[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), lab[~m])
    print('  half %d: stack %.3f, A %.3f x (n/10)^%.3f' % (int(m[0]), w[0], w[1], w[2]))
print('global + size exponent on A %.4f | paired %+.4f +- %.4f' % (t.mean(), (t - g).mean(), boot(t - g)))
