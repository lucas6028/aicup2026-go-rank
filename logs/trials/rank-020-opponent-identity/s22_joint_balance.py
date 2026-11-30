"""Step 22: balance per split (40 + 40) or over all 800 test questions (80)?

Since S003 the submission forces exactly 40 answers per level in the public split and 40 in the private split.
That holds only if the organisers stratified each split. If they balanced the 800 questions and split them at
random, a split holds 40 +- 4 of a level, and forcing 40 moves questions to wrong levels.
"80 per level over all 800" is the weaker assumption: it is true in both cases.

Label-free hint (s19, s21): the expected mean level is 4.13 on public and 4.40 on private (dev: 4.50, unbiased),
and prior matching per split needs a tilt of ~1 nat per level on public but ~0.2 on private. One population
shift cannot produce both; a random split of a balanced 800 can (the two halves deviate in opposite directions).

Dev simulation (labels used for scoring only): each dev draw (380 questions, 38 per level) is cut into two halves
  (a) at random, (b) stratified (19 per level each),
and decoded (1) per half with forced n/10 per level, (2) jointly with forced 38 per level, (3) jointly after prior
matching. Scores are reported for the whole draw and for one half ("public").
Then the test file is decoded jointly (80 per level) and written as a variant candidate.

    s22_joint_balance.py <params name> <candidate tag>
"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

NAME, TAG = sys.argv[1], sys.argv[2]
QPRE = sys.argv[3] if len(sys.argv) > 3 else NAME.replace('_sim', '_simtest')     # prefix of the test log-prob file (idc_final for the all-players gallery)
OUT = os.path.join(oppid.DATA, 'oppid')


def prior_match(lp, iters=300):
    n, K = lp.shape
    logu = np.zeros(K)
    for _ in range(iters):
        z = lp + logu
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        step = np.log((n / K) / np.maximum(p.sum(0), 1e-9))
        logu += 0.5 * step
        if np.abs(step).max() < 1e-4:
            break
    return lp + logu, logu


def bal(lp, counts):
    """Balanced assignment with given per-level counts (uneven allowed)."""
    cols = np.repeat(np.arange(10), counts)
    r, c = linear_sum_assignment(-ek.expected_score_matrix(lp)[:, cols])
    pred = np.empty(len(lp), int); pred[r] = cols[c]
    return pred


def even_counts(n):
    base = np.full(10, n // 10)
    base[:n - base.sum()] += 1                      # only used when n is not a multiple of 10
    return base


z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
R = z['LLa'].shape[0]
d = ek.make_draws('dev', R=200)
lab = d['label'][:R]
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
pipe = st + z['LLa'] + z['LLb']
rng = np.random.default_rng(22)
out = {k: [] for k in ('rand per-half', 'rand joint', 'rand joint+pm', 'strat per-half', 'strat joint', 'strat joint+pm')}
out_h = {k: [] for k in out}
dev_mean = []
for r in range(R):
    lp, y = pipe[r], lab[r]
    Q = len(y)
    for rep in range(25):
        for mode in ('rand', 'strat'):
            if mode == 'rand':
                h = np.zeros(Q, bool); h[rng.choice(Q, Q // 2, replace=False)] = True
            else:
                h = np.zeros(Q, bool)
                for l in range(10):
                    ii = np.flatnonzero(y == l); h[rng.choice(ii, len(ii) // 2, replace=False)] = True
            p1 = np.empty(Q, int)
            p1[h] = bal(lp[h], even_counts(h.sum())); p1[~h] = bal(lp[~h], even_counts((~h).sum()))
            p2 = bal(lp, np.full(10, Q // 10))
            p3 = bal(prior_match(lp)[0], np.full(10, Q // 10))
            for k, p in (('per-half', p1), ('joint', p2), ('joint+pm', p3)):
                s = ek.per_question_score(p, y)
                out[f'{mode} {k}'].append(s.mean()); out_h[f'{mode} {k}'].append(s[h].mean())
print(f'dev draws 0-{R - 1}, 25 random cuts each; score of the whole draw | of one half ("public")')
for k in out:
    print(f'  {k:16s}: {np.mean(out[k]):.4f} | {np.mean(out_h[k]):.4f}')
print(f"  cost of forcing per-half balance when the cut is random: {np.mean(out['rand per-half']) - np.mean(out['rand joint']):+.4f} (whole), "
      f"cost of joint decoding when the cut is stratified: {np.mean(out['strat joint']) - np.mean(out['strat per-half']):+.4f}")

t = np.load(os.path.join(OUT, f'{QPRE}_qlogp_test_{TAG}.npz'))
key = 'stack_x_AB' if 'stack_x_AB' in t.files else 'stack_x_A'
sub = pd.read_csv(stacker.SAMPLE_SUB)
assert (t['qid'] == sub['question_id'].to_numpy()).all()
pub = sub['question_id'].str.startswith('pub').to_numpy()
lp = t[key]
perm = np.random.default_rng([7, 0]).permutation(len(lp))
per = np.empty(len(lp), int)
for m in (pub, ~pub):
    ii = np.flatnonzero(m); pp = np.random.default_rng([7, 0]).permutation(len(ii))
    per[ii[pp]] = ek.decode_balanced(lp[ii[pp]], per_level=40)
joint = np.empty(len(lp), int); joint[perm] = bal(lp[perm], np.full(10, 80))
lpm, logu = prior_match(lp)
jpm = np.empty(len(lp), int); jpm[perm] = bal(lpm[perm], np.full(10, 80))
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print('\ntest, 800 questions:')
print('  prior-matching log-weights over all 800:', logu)
for nm, p in (('joint 80 per level', joint), ('joint 80 per level + prior matching', jpm)):
    print(f'  {nm}: public counts per level {np.bincount(p[pub], minlength=10).tolist()} | private {np.bincount(p[~pub], minlength=10).tolist()}'
          f' | differs from the per-split answers on {np.mean(p != per):.3f} (public {np.mean(p[pub] != per[pub]):.3f}, private {np.mean(p[~pub] != per[~pub]):.3f})')
    slug = 'joint80' if nm.endswith('level') else 'joint80pm'
    outp = os.path.join(HERE, 'candidates', f'candidate_{TAG}_{key}_{slug}.csv')
    pd.DataFrame({'question_id': sub['question_id'], 'pred_rank': np.array(oppid.LEVELS)[p]}).to_csv(outp, index=False, lineterminator='\n')
    print('  wrote', os.path.basename(outp))
