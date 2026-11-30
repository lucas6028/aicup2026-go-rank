"""Step 23: use the average of the two stage-F stacks (frozen L1 with the 8-visit engine, and A10 with the 1-visit
engine) as the base of the pipeline, instead of L1 alone.

The two stacks have the same dev-CV score (0.6762 / 0.6769) and differ only in the engine source; on public
A10 scored 0.6436 and L1 0.6312, a difference rank-017 judged to be noise. Averaging their log-probs is the
choice that does not pick one of them on a public score. No parameter is fitted.

Dev (third dev read of this trial; draws 0-7, the saved identity evidence of `idc_sim`): L1 base, A10 base, average.
Test: the averaged base + the same identity evidence, decoded jointly (80 per level over the 800 questions).

    s23_stack_average.py <params name> <tag>          e.g. idc_sim 20261111_idc
"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

NAME, TAG = sys.argv[1], sys.argv[2]
OUT = os.path.join(oppid.DATA, 'oppid')


def norm(lp):
    return lp - np.logaddexp.reduce(lp, -1, keepdims=True)


z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
LL = z['LLa'] + z['LLb']
R = LL.shape[0]
d = ek.make_draws('dev', R=200)
dr = dict(pid=d['pid'][:R], label=d['label'][:R], n=d['n'][:R])
l1 = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R])
a10 = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine-permove-permove_opp-hand-spread.npz'))['oof'][:R])
avg = 0.5 * (l1 + a10)
print(f'dev draws 0-{R - 1}, balanced decode (player-bootstrap SE):')
for name, base in (('L1 stack', l1), ('A10 stack', a10), ('average of the two', avg)):
    r0 = ek.evaluate_questions(norm(base), 'dev', dr, boot=200)['balanced']
    r1 = ek.evaluate_questions(norm(base + LL), 'dev', dr, boot=200)['balanced']
    print(f'  {name:20s}: alone {r0["mean"]:.4f} +/- {r0["se"]:.4f} | x identity {r1["mean"]:.4f} +/- {r1["se"]:.4f} (exact {r1["exact"]:.3f})')

sub = pd.read_csv(stacker.SAMPLE_SUB)
t1 = np.load(os.path.join(stacker.STACK, 'test_qlogp_l1_ord_tau_full_20261110.npz')); t2 = np.load(os.path.join(stacker.STACK, 'test_qlogp_a10_v3_full_20261110.npz'))
assert (t1['qid'] == sub['question_id'].to_numpy()).all() and (t2['qid'] == t1['qid']).all()
for qpre, tag in ((NAME.replace('_sim', '_simtest'), TAG), (NAME.replace('_sim', '_final'), TAG + '_allgal')):
    f = os.path.join(OUT, f'{qpre}_qlogp_test_{tag}.npz')
    if not os.path.exists(f):
        print('skip (not built):', os.path.basename(f))
        continue
    q = np.load(f)
    key = 'stack_x_AB' if 'stack_x_AB' in q.files else 'stack_x_A'
    ll = q[key] - q['stack']                                   # the identity evidence that was added to the L1 base
    assert np.allclose(q['stack'], t1['logp'])
    lp = 0.5 * (norm(t1['logp']) + norm(t2['logp'])) + ll
    perm = np.random.default_rng([7, 0]).permutation(len(lp))
    cols = np.repeat(np.arange(10), 80)
    r, c = linear_sum_assignment(-ek.expected_score_matrix(lp[perm])[:, cols])
    pred = np.empty(len(lp), int); pred[perm[r]] = cols[c]
    outp = os.path.join(HERE, 'candidates', f'candidate_{tag}_stackavg_x_AB_joint80.csv')
    pd.DataFrame({'question_id': sub['question_id'], 'pred_rank': np.array(oppid.LEVELS)[pred]}).to_csv(outp, index=False, lineterminator='\n')
    pub = sub['question_id'].str.startswith('pub').to_numpy()
    ref = pd.read_csv(os.path.join(HERE, '..', '..', 'submissions', '2026-11-11_1549_rank_identity-idc-joint80.csv'))
    dif = np.array(oppid.LEVELS)[pred] != ref['pred_rank'].to_numpy()
    print(f'wrote {os.path.basename(outp)} | 80 per level: {bool((np.bincount(pred, minlength=10) == 80).all())} | differs from S012 on {int(dif[pub].sum())} of 400 public, {int(dif[~pub].sum())} of 400 private')
