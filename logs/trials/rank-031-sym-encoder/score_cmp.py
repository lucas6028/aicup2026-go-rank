"""rank-031: one direction-A composition against another. Calib only (READS CALIB LABELS).

    score_cmp.py <tags of the reference, + separated> <tags of the candidate, + separated> [n_se]    exit 0 = PASS, 3 = FAIL

Each side = stack + the MEAN of the evidence files data/oppid/val/LL_calib_<tag>.npz, with the two weights (stack, A)
fitted by cross-entropy; expected-score decoding; draws 0-7. Two readings: weights fitted in-sample on calib, and
2-fold by player (weights from one half of the calib players, scored on the other half).
PASS: the 2-fold paired difference is at least n_se paired standard errors (player bootstrap; default 2, notes.md
section 17) AND the in-sample paired difference is above zero.
"""
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402
import stacker  # noqa: E402

V = os.path.join(ROOT, 'data', 'oppid', 'val')
rtags, ctags = sys.argv[1].split('+'), sys.argv[2].split('+')
NSE = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
R = 8
d = stacker.calib_draws(R=200, seed=0)
lab, pidq = d['label'][:R], d['pid'][:R]
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R].astype(np.float64)
st = st - np.logaddexp.reduce(st, -1, keepdims=True)
ref = sum(np.load(os.path.join(V, 'LL_calib_%s.npz' % t))['LLa'][:R] for t in rtags) / len(rtags)
cand = sum(np.load(os.path.join(V, 'LL_calib_%s.npz' % t))['LLa'][:R] for t in ctags) / len(ctags)
players = np.unique(pidq)
pi = np.searchsorted(players, pidq)


def ce(lp, m=None):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    v = -np.take_along_axis(lp, lab[..., None], -1)[..., 0]
    return float(v.mean() if m is None else v[m].mean())


def boot(x, B_=400, seed=0):
    rng = np.random.default_rng(seed)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B_, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def fit(a, m=None):
    return minimize(lambda p: ce(p[0] * st + p[1] * a, m), [1.0, 1.0], method='L-BFGS-B').x


def sc(z):
    return np.stack([ek.per_question_score(ek.decode_expscore(z[r]), lab[r]) for r in range(R)])


def scored(a, masks=None):
    if masks is None:
        w = fit(a)
        return sc(w[0] * st + w[1] * a), ce(w[0] * st + w[1] * a)
    e = np.zeros(lab.shape)
    for m in masks:
        w = fit(a, m)
        e[~m] = sc(w[0] * st + w[1] * a)[~m]
    return e, None


print('calib, draws 0-7 | reference: mean(%s) | candidate: mean(%s)' % (', '.join(rtags), ', '.join(ctags)))
e0, c0 = scored(ref)
e1, c1 = scored(cand)
d_in = (e1 - e0).mean()
print('  in-sample weights: reference %.4f (CE %.4f) | candidate %.4f (CE %.4f) | paired %+.4f +- %.4f' % (e0.mean(), c0, e1.mean(), c1, d_in, boot(e1 - e0)))
rng = np.random.default_rng(0)
half = rng.permutation(len(players)) < len(players) // 2
mA = half[pi]
f0, _ = scored(ref, (mA, ~mA))
f1, _ = scored(cand, (mA, ~mA))
d2, s2 = (f1 - f0).mean(), boot(f1 - f0)
print('  2-fold by player:  reference %.4f | candidate %.4f | paired %+.4f +- %.4f' % (f0.mean(), f1.mean(), d2, s2))
ok = d2 >= NSE * s2 and d_in > 0
print('GATE (2-fold paired >= %g paired SE and in-sample paired > 0): %s' % (NSE, 'PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 3)
