"""rank-031: score direction-A files next to the stack, NO direction B (the setup since S017). READS LABELS of the set.

    score_a.py set=calib|dev|holdout ref=<LL npz> <LL npz> [...] [w=ws,wa]

Lines per file: stack x A with weights (1, 1) (S018's form) and with fixed weights w (default: C6's weights fitted on
the OTHER labelled set with e2dp, from rank-030's r30_weights.json: calib is scored with the dev weights, dev with the
calib weights, holdout with calib + dev). Expected-score decoder, draws 0-7, paired to `ref` by player bootstrap.
holdout refuses unless HOLDOUT_FINAL=1.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402
import stacker  # noqa: E402

files = [a for a in sys.argv[1:] if '=' not in a]
OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
SET = OPTS.get('set', 'calib')
R = 8
W30 = json.load(open(os.path.join(ROOT, 'logs', 'trials', 'rank-030-prior-shift', 'r30_weights.json')))
if SET == 'dev':
    d = ek.make_draws('dev', R=200)
    st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
    w = W30['calib']
elif SET == 'calib':
    d = stacker.calib_draws(R=200, seed=0)
    st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R]
    w = W30['dev']
else:
    assert SET == 'holdout' and os.environ.get('HOLDOUT_FINAL') == '1', 'holdout is single-use: set HOLDOUT_FINAL=1 for the one pre-registered read'
    d = ek.make_draws('holdout', R=200)
    st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_holdout_l1.npz'))['logp'][:R]
    w = W30['calib+dev']
if 'w' in OPTS:
    w = [float(x) for x in OPTS['w'].split(',')]
lab, n, pidq = d['label'][:R], d['n'][:R], d['pid'][:R]
st = st.astype(np.float64) - np.logaddexp.reduce(st.astype(np.float64), -1, keepdims=True)
players = np.unique(pidq)


def per_q(lp):
    return np.stack([ek.per_question_score(ek.decode_expscore(lp[r]), lab[r]) for r in range(R)])


def boot(x, B=400, seed=0):
    rng = np.random.default_rng(seed)
    pi = np.searchsorted(players, pidq)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def ce(lp):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    return float(-np.take_along_axis(lp, lab[..., None], -1).mean())


def line(name, lp, ref=None):
    e = per_q(lp)
    t = '  %-34s %.4f +- %.4f | CE %.4f | n=5/10/15/20: %s' % (name, e.mean(), boot(e), ce(lp), ' / '.join('%.3f' % e[n == k].mean() for k in (5, 10, 15, 20)))
    if ref is not None:
        dl = e - ref
        t += ' | paired %+.4f +- %.4f (better %.3f, worse %.3f)' % (dl.mean(), boot(dl), (dl > 0).mean(), (dl < 0).mean())
    print(t, flush=True)
    return e


print('SET %s, draws 0-%d, %d questions per draw, %d players | fixed weights (stack, A) = (%.3f, %.3f)' % (SET, R - 1, lab.shape[1], len(players), w[0], w[1]))
line('stack alone', st)
za = np.load(OPTS['ref'])['LLa'][:R]
print('reference', OPTS['ref'])
r1 = line('stack x A  (1, 1)', st + za)
rw = line('stack x A  fixed weights', w[0] * st + w[1] * za)
line('A alone', za)
for f in files:
    a = np.load(f)['LLa'][:R]
    print(f)
    line('stack x A  (1, 1)', st + a, r1)
    line('stack x A  fixed weights', w[0] * st + w[1] * a, rw)
    line('A alone', a)
    line('stack x (A_ref + A_new) / 2, fixed w', w[0] * st + w[1] * 0.5 * (a + za), rw)
