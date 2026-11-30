"""rank-024 s1: score LL files on dev (THIS READS DEV LABELS; every run is logged in notes.md section "dev reads").

    s1_score.py <LL npz> [<LL npz> ...] [ref=<LL npz>] [set=dev|calib|holdout] [stack=<npz with oof/logp>]

For each file: stack alone, stack x A, stack x A x B with the expected-score decoder (the decoder of S013 / S014, primary)
and the balanced decoder, question cross-entropy, the curve by question size, and the paired difference to `ref`
(player bootstrap). Draws 0..7. The stack on dev is the stage-F out-of-fold prediction (never fitted on the scored
player); on calib it is the stack fitted on dev only (rank-020 s7).
holdout: refuses unless HOLDOUT_FINAL=1; the stack is then the frozen final model's holdout prediction.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402
import stacker  # noqa: E402

files = [a for a in sys.argv[1:] if '=' not in a]
OPTS = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
SET = OPTS.get('set', 'dev')
R = 8
if SET == 'dev':
    d = ek.make_draws('dev', R=200)
    st = np.load(OPTS.get('stack') or os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
elif SET == 'calib':
    d = stacker.calib_draws(R=200, seed=0)
    st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R]
else:
    assert SET == 'holdout' and os.environ.get('HOLDOUT_FINAL') == '1', 'holdout is single-use: set HOLDOUT_FINAL=1 for the one final run'
    d = ek.make_draws('holdout', R=200)
    st = np.load(OPTS['stack'])['logp'][:R]
lab, n, pidq = d['label'][:R], d['n'][:R], d['pid'][:R]
st = st - np.logaddexp.reduce(st, -1, keepdims=True)
players = np.unique(pidq)


def per_q(lp, dec):
    return np.stack([ek.per_question_score(dec(lp[r]), lab[r]) for r in range(R)])           # [R, Q]


def boot(x, B=400, seed=0):
    """SE of the mean of x [R, Q] by resampling players."""
    rng = np.random.default_rng(seed)
    pi = np.searchsorted(players, pidq)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def ce(lp):
    lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
    return float(-np.take_along_axis(lp, lab[..., None], -1).mean())


def line(name, lp):
    e, b = per_q(lp, ek.decode_expscore), per_q(lp, ek.decode_balanced)
    cur = ' / '.join('%.3f' % e[n == k].mean() for k in (5, 10, 15, 20))
    print('  %-22s expscore %.4f +- %.4f | balanced %.4f | CE %.4f | n=5/10/15/20: %s' % (name, e.mean(), boot(e), b.mean(), ce(lp), cur), flush=True)
    return e


print('SET %s, draws 0-%d, %d questions per draw, %d players' % (SET, R - 1, lab.shape[1], len(players)))
line('stack alone', st)
ref = None
if 'ref' in OPTS:
    z = np.load(OPTS['ref'])
    ref = per_q(st + z['LLa'][:R] + z['LLb'][:R], ek.decode_expscore)
    ref_ce = ce(st + z['LLa'][:R] + z['LLb'][:R])
    print('reference %s: expscore %.4f' % (OPTS['ref'], ref.mean()))
def load_ll(f):
    """'A.npz' or 'A.npz+B.npz' (LLa from the first, LLb from the second; '+B1+B2' adds two B terms)."""
    parts = f.split('+')
    z = np.load(parts[0])
    out = dict(LLa=z['LLa'][:R], LLb=z['LLb'][:R] if len(parts) == 1 else sum(np.load(b)['LLb'][:R] for b in parts[1:]))
    return out


for f in files:
    z = load_ll(f)
    print(f)
    line('stack x A', st + z['LLa'][:R])
    e = line('stack x A x B', st + z['LLa'][:R] + z['LLb'][:R])
    line('A alone', z['LLa'][:R])
    line('B alone', z['LLb'][:R])
    if ref is not None:
        dlt = e - ref
        print('  paired difference to the reference: %+.4f +- %.4f (player bootstrap); better on %.3f of questions, worse on %.3f' % (
            dlt.mean(), boot(dlt), (dlt > 0).mean(), (dlt < 0).mean()))
