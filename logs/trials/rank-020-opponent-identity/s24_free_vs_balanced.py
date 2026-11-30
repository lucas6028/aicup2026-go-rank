"""Step 24: is any balance constraint still worth having?

The balanced decoder dates from S003, when the model's answers piled up at D and 6D. With the identity pipeline the
dev read itself shows the constraint no longer pays even when it is exactly true: on dev (38 per level, exact)
balanced 0.7454, unconstrained expected-score decoding 0.7488 (final_dev_idc.txt).
On test nothing says the 800 questions are exactly 80 per level: the splits are not stratified by level (S012),
the four num_games groups have different expected mean levels, and the overall expected mean level is 4.27.

Dev simulation (labels for scoring only). From each dev draw a question set with a NON-balanced level mix is
drawn (levels multinomial, as if every test player were drawn independently from the 10 levels with equal
chance; and a kyu-heavy mix), and decoded three ways:
   balanced   exactly n/10 per level (rounded)        free   expected-score argmax, no constraint
   capped     free, but no level may get more than 1.5 x n/10 answers (a loose guard against a collapse)
Then the test file is decoded `free` and `capped` and written as variant candidates.

    s24_free_vs_balanced.py <params name> <tag>
"""
import sys, os
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

NAME, TAG = sys.argv[1], sys.argv[2]
QPRE = sys.argv[3] if len(sys.argv) > 3 else NAME.replace('_sim', '_simtest')
OUT = os.path.join(oppid.DATA, 'oppid')


def assign(lp, counts):
    cols = np.repeat(np.arange(10), counts)
    E = ek.expected_score_matrix(lp)[:, cols]
    r, c = linear_sum_assignment(-E)
    pred = np.full(len(lp), -1); pred[r] = cols[c]
    return pred


def balanced(lp):
    n = len(lp)
    counts = np.full(10, n // 10); counts[:n - counts.sum()] += 1
    return assign(lp, counts)


def capped(lp, factor=1.5):
    n = len(lp)
    return assign(lp, np.full(10, int(np.ceil(factor * n / 10))))      # more slots than questions: each level at most the cap


def free(lp):
    return ek.decode_expscore(lp)


z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
R = z['LLa'].shape[0]
d = ek.make_draws('dev', R=200)
lab = d['label'][:R]
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
pipe = st + z['LLa'] + z['LLb']
rng = np.random.default_rng(24)
kyu_heavy = np.array([1.2, 1.1, 1.3, 1.2, 0.9, 0.9, 0.9, 0.9, 0.8, 0.8]); kyu_heavy /= kyu_heavy.sum()
res = {}
for mix_name, probs in (('exactly balanced (the dev draw as it is)', None), ('multinomial, equal chances', np.full(10, 0.1)), ('kyu-heavy (close to the test estimate)', kyu_heavy)):
    sc = {k: [] for k in ('balanced', 'free', 'capped')}
    for r in range(R):
        for rep in range(1 if probs is None else 20):
            if probs is None:
                sel = np.arange(len(lab[r]))
            else:
                cnt = np.minimum(rng.multinomial(250, probs), 38)
                sel = np.concatenate([rng.choice(np.flatnonzero(lab[r] == l), cnt[l], replace=False) for l in range(10)])
            sel = rng.permutation(sel)
            lp, y = pipe[r][sel], lab[r][sel]
            for k, f in (('balanced', balanced), ('free', free), ('capped', capped)):
                sc[k].append(ek.per_question_score(f(lp), y).mean())
    res[mix_name] = {k: float(np.mean(v)) for k, v in sc.items()}
    print(f'dev, level mix {mix_name:42s}: balanced {res[mix_name]["balanced"]:.4f} | free {res[mix_name]["free"]:.4f} | capped {res[mix_name]["capped"]:.4f}')

t = np.load(os.path.join(OUT, f'{QPRE}_qlogp_test_{TAG}.npz'))
key = 'stack_x_AB' if 'stack_x_AB' in t.files else 'stack_x_A'
sub = pd.read_csv(stacker.SAMPLE_SUB)
assert (t['qid'] == sub['question_id'].to_numpy()).all()
lp = t[key]
pub = sub['question_id'].str.startswith('pub').to_numpy()
perm = np.random.default_rng([7, 0]).permutation(len(lp))
ref = pd.read_csv(os.path.join(HERE, '..', '..', 'submissions', '2026-11-11_1549_rank_identity-idc-joint80.csv'))['pred_rank'].to_numpy()
for slug, f in (('free', free), ('capped', capped)):
    pred = np.empty(len(lp), int); pred[perm] = f(lp[perm])
    outp = os.path.join(HERE, 'candidates', f'candidate_{TAG}_{key}_{slug}.csv')
    pd.DataFrame({'question_id': sub['question_id'], 'pred_rank': np.array(oppid.LEVELS)[pred]}).to_csv(outp, index=False, lineterminator='\n')
    dif = np.array(oppid.LEVELS)[pred] != ref
    print(f'test {slug:6s}: answers per level {np.bincount(pred, minlength=10).tolist()} (public {np.bincount(pred[pub], minlength=10).tolist()}) | differs from S012 on {int(dif[pub].sum())} of 400 public, {int(dif[~pub].sum())} of 400 private | wrote {os.path.basename(outp)}')
