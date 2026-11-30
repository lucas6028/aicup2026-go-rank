"""rank-031: calib comparison of direction-A files in C6's form, the two weights fitted IN-SAMPLE on calib for each file
(rank-030 section 9 scored G1 / G2 this way). READS CALIB LABELS. No dev, no holdout.

    score_w.py ref=<LL npz> <LL npz> [...]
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

files = [a for a in sys.argv[1:] if '=' not in a]
OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
R = 8
d = stacker.calib_draws(R=200, seed=0)
lab, n, pidq = d['label'][:R], d['n'][:R], d['pid'][:R]
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R].astype(np.float64)
st = st - np.logaddexp.reduce(st, -1, keepdims=True)
players = np.unique(pidq)


def ce(lp):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    return float(-np.take_along_axis(lp, lab[..., None], -1).mean())


def boot(x, B=400, seed=0):
    rng = np.random.default_rng(seed)
    pi = np.searchsorted(players, pidq)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def run(f):
    a = np.load(f)['LLa'][:R]
    w = minimize(lambda p: ce(p[0] * st + p[1] * a), [1.0, 1.0], method='L-BFGS-B').x
    z = w[0] * st + w[1] * a
    e = np.stack([ek.per_question_score(ek.decode_expscore(z[r]), lab[r]) for r in range(R)])
    return w, ce(z), e


w0, c0, e0 = run(OPTS['ref'])
print('calib, draws 0-7, weights (stack, A) fitted in-sample on calib for each file')
print('  %-44s w (%.3f, %.3f) CE %.4f score %.4f +- %.4f | n=5/10/15/20: %s' % (
    os.path.basename(OPTS['ref']) + ' (reference)', w0[0], w0[1], c0, e0.mean(), boot(e0), ' / '.join('%.3f' % e0[n == k].mean() for k in (5, 10, 15, 20))))
for f in files:
    w, c, e = run(f)
    dl = e - e0
    print('  %-44s w (%.3f, %.3f) CE %.4f score %.4f +- %.4f | n=5/10/15/20: %s | paired %+.4f +- %.4f (better %.3f, worse %.3f)' % (
        os.path.basename(f), w[0], w[1], c, e.mean(), boot(e), ' / '.join('%.3f' % e[n == k].mean() for k in (5, 10, 15, 20)),
        dl.mean(), boot(dl), (dl > 0).mean(), (dl < 0).mean()))
