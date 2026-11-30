"""rank-031: do several direction-A files help together? Calib only (READS CALIB LABELS; no dev, no holdout).

    score_ens.py <LL npz> <LL npz> [...]          the first file is the reference (e2dp)

Forms, each with weights fitted in-sample on calib by cross-entropy and scored with the expected-score decoder:
  one file            ws * stack + wa * A_i                                 (2 weights)
  mean of the files   ws * stack + wa * mean_i A_i                          (2 weights)
  free weights        ws * stack + sum_i w_i * A_i                          (1 + k weights)
and a 2-fold check by player of the last two (weights from one half of the calib players, scored on the other half).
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

files = sys.argv[1:]
R = 8
d = stacker.calib_draws(R=200, seed=0)
lab, n, pidq = d['label'][:R], d['n'][:R], d['pid'][:R]
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R].astype(np.float64)
st = st - np.logaddexp.reduce(st, -1, keepdims=True)
A = [np.load(f)['LLa'][:R] for f in files]
players = np.unique(pidq)
pi = np.searchsorted(players, pidq)


def ce(lp, m=None):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    v = -np.take_along_axis(lp, lab[..., None], -1)[..., 0]
    return float(v.mean() if m is None else v[m].mean())


def boot(x, B=400, seed=0):
    rng = np.random.default_rng(seed)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def fit(parts, m=None):
    return minimize(lambda p: ce(sum(w * x for w, x in zip(p, parts)), m), np.ones(len(parts)), method='L-BFGS-B').x


def sc(z):
    return np.stack([ek.per_question_score(ek.decode_expscore(z[r]), lab[r]) for r in range(R)])


def line(name, parts, ref=None):
    w = fit(parts)
    z = sum(a * b for a, b in zip(w, parts))
    e = sc(z)
    t = '  %-34s w %s CE %.4f score %.4f +- %.4f' % (name, np.round(w, 3), ce(z), e.mean(), boot(e))
    if ref is not None:
        t += ' | paired %+.4f +- %.4f' % ((e - ref).mean(), boot(e - ref))
    print(t, flush=True)
    return e


print('calib, draws 0-7; files:', [os.path.basename(f) for f in files])
e0 = line('reference alone', [st, A[0]])
for f, a in zip(files[1:], A[1:]):
    line(os.path.basename(f)[9:-4] + ' alone', [st, a], e0)
mean = sum(A) / len(A)
line('mean of all files', [st, mean], e0)
line('free weights', [st] + A, e0)
# 2-fold by player: weights from one half, scored on the other
rng = np.random.default_rng(0)
half = rng.permutation(len(players)) < len(players) // 2
mA = half[pi]
for name, parts in (('reference alone', [st, A[0]]), ('mean of all files', [st, mean]), ('free weights', [st] + A)):
    e = np.zeros(lab.shape)
    for m in (mA, ~mA):
        w = fit(parts, m)
        z = sum(a * b for a, b in zip(w, parts))
        e[~m] = sc(z)[~m]
    if name == 'reference alone':
        ex = e
        print('  2-fold by player: %-22s score %.4f' % (name, e.mean()))
    else:
        print('  2-fold by player: %-22s score %.4f | paired to the reference %+.4f +- %.4f' % (name, e.mean(), (e - ex).mean(), boot(e - ex)))
