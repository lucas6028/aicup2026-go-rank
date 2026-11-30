"""Step 19 (label-free on test): is the test really 40 questions per level per split?

The submission decoder forces exactly 40 answers per level in each split (S003's assumption; it was worth +0.011
then and could not be checked). With a sharper posterior the expected number of questions per level,
sum_q P(level | q), is an estimate of the true mix. The same estimator on dev draws (true mix: 38 per level)
shows its bias. Also: how much would the answers change without the balance constraint?
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

OUT = os.path.join(oppid.DATA, 'oppid')
NAME = sys.argv[1] if len(sys.argv) > 1 else 'idc_sim'
TAG = sys.argv[2] if len(sys.argv) > 2 else '20261111_idc'
np.set_printoptions(precision=1, suppress=True, linewidth=200)


def probs(lp):
    lp = lp - lp.max(-1, keepdims=True)
    p = np.exp(lp)
    return p / p.sum(-1, keepdims=True)


# dev: bias of the estimator
z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
R = z['LLa'].shape[0]
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
pd_ = probs(st + z['LLa'] + z['LLb'])
print('levels:                      ', '    '.join(oppid.LEVELS))
print('dev, expected count per level (true 38 each), mean over draws: ', pd_.sum(1).mean(0))
print('dev, per-draw SD of the expected count:                        ', pd_.sum(1).std(0))
print('dev, stack alone:                                              ', probs(st).sum(1).mean(0))

t = np.load(os.path.join(OUT, f"{NAME.replace('_sim', '_simtest')}_qlogp_test_{TAG}.npz"))
qid = t['qid']
key = 'stack_x_AB' if 'stack_x_AB' in t.files else 'stack_x_A'
pub = np.char.startswith(qid, 'pub')
for nm, m in (('public', pub), ('private', ~pub)):
    p = probs(t[key][m]); ps = probs(t['stack'][m])
    print(f'test {nm:7s} expected count per level (40 each if balanced), pipeline: ', p.sum(0), ' | stack alone: ', ps.sum(0))
    e = ek.expected_score_matrix(t[key][m])
    bal = ek.decode_balanced(t[key][m], per_level=40); free = ek.decode_expscore(t[key][m])
    print(f'   answers without the balance constraint: counts {np.bincount(free, minlength=10).tolist()} | differ from the balanced answers on {np.mean(bal != free):.3f} of questions'
          f' | self-estimated expected score: balanced {e[np.arange(len(e)), bal].mean():.4f}, free {e[np.arange(len(e)), free].mean():.4f}')
# the same self-estimate on dev, where it can be compared with the truth
d = ek.make_draws('dev', R=200)
lab = d['label'][:R]
se, sc = [], []
for r in range(R):
    lp = st[r] + z['LLa'][r] + z['LLb'][r]
    e = ek.expected_score_matrix(lp); bal = ek.decode_balanced(lp)
    se.append(e[np.arange(len(e)), bal].mean()); sc.append(ek.per_question_score(bal, lab[r]).mean())
print(f'dev: self-estimated expected score of the balanced answers {np.mean(se):.4f} vs their true score {np.mean(sc):.4f} (calibration of the posterior)')
