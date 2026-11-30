"""rank-031: does ONE more direction-A file help the mean of the files already in use? Calib only (READS CALIB LABELS).

    score_add.py <new LL npz> <LL npz in use> [<LL npz in use> ...]        exit 0 = PASS, 3 = FAIL

Reference = stack + mean of the files in use; candidate = stack + mean of those and the new file; both with the two
weights (stack, A) fitted by cross-entropy; expected-score decoding; draws 0-7. Two readings: weights fitted in-sample
on calib, and 2-fold by player (weights from one half of the calib players, scored on the other half).
PASS (pre-registered, notes.md section 14): the 2-fold paired difference is at least one paired standard error
(player bootstrap) AND the in-sample paired difference is above zero.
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

new, used = sys.argv[1], sys.argv[2:]
R = 8
d = stacker.calib_draws(R=200, seed=0)
lab, pidq = d['label'][:R], d['pid'][:R]
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R].astype(np.float64)
st = st - np.logaddexp.reduce(st, -1, keepdims=True)
A = [np.load(f)['LLa'][:R] for f in used]
B = np.load(new)['LLa'][:R]
ref = sum(A) / len(A)
cand = (sum(A) + B) / (len(A) + 1)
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


print('calib, draws 0-7 | in use: %s | new: %s' % ([os.path.basename(f) for f in used], os.path.basename(new)))
e0, c0 = scored(ref)
e1, c1 = scored(cand)
eb, cb = scored(B)
d_in = (e1 - e0).mean()
print('  in-sample weights: mean in use %.4f (CE %.4f) | with the new file %.4f (CE %.4f) | paired %+.4f +- %.4f | new file alone %.4f (CE %.4f)' % (
    e0.mean(), c0, e1.mean(), c1, d_in, boot(e1 - e0), eb.mean(), cb))
rng = np.random.default_rng(0)
half = rng.permutation(len(players)) < len(players) // 2
mA = half[pi]
f0, _ = scored(ref, (mA, ~mA))
f1, _ = scored(cand, (mA, ~mA))
d2, s2 = (f1 - f0).mean(), boot(f1 - f0)
print('  2-fold by player:  mean in use %.4f | with the new file %.4f | paired %+.4f +- %.4f' % (f0.mean(), f1.mean(), d2, s2))
ok = d2 >= s2 and d_in > 0
print('GATE (2-fold paired >= 1 paired SE and in-sample paired > 0): %s' % ('PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 3)
