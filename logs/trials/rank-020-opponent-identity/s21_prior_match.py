"""Step 21: use the "equal number of questions per level" assumption inside the posterior, not only in the decoder.

The submission decoder already forces n/10 answers per level. If the posteriors of a question set are shifted as a
whole (on test the kyu levels are over-predicted: s19), the assignment is made on biased expected scores. Prior
matching (Saerens-style, here by iterative proportional fitting) finds one weight per level, u, such that the
expected number of questions per level, sum_q softmax(logp_q + log u), equals n/10, and decodes on logp + log u.
It adds no fitted parameter and no new assumption; it is the balance assumption applied consistently.

Checked on dev (truly balanced, no shift): it must not hurt. Checked on dev with an artificial shift added to the
log-probs (every question looks `k` levels weaker / stronger, plus one level made 2x more likely): it should
recover most of the loss. Then written for test as a variant candidate.

    s21_prior_match.py <params name> <candidate tag>       e.g. idc_sim 20261111_idc
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

NAME, TAG = sys.argv[1], sys.argv[2]
OUT = os.path.join(oppid.DATA, 'oppid')


def prior_match(lp, iters=200):
    n, K = lp.shape
    logu = np.zeros(K)
    for _ in range(iters):
        z = lp + logu
        z = z - z.max(1, keepdims=True)
        p = np.exp(z); p /= p.sum(1, keepdims=True)
        cur = p.sum(0)
        step = np.log((n / K) / np.maximum(cur, 1e-9))
        logu += 0.5 * step
        if np.abs(step).max() < 1e-4:
            break
    return lp + logu, logu


def dev_score(lps, lab, pm):
    sc = []
    for r in range(len(lps)):
        lp = prior_match(lps[r])[0] if pm else lps[r]
        perm = np.random.default_rng([7, r]).permutation(lp.shape[0])
        pred = np.empty(lp.shape[0], int); pred[perm] = ek.decode_balanced(lp[perm])
        sc.append(ek.per_question_score(pred, lab[r]))
    return np.array(sc)


z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
R = z['LLa'].shape[0]
d = ek.make_draws('dev', R=200)
lab = d['label'][:R]
dr = dict(pid=d['pid'][:R], label=lab)
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
pipe = st + z['LLa'] + z['LLb']
lev = np.arange(10)[None, None, :]
print('dev, draws 0-%d, balanced decode: plain vs with prior matching (difference with paired player-bootstrap SE)' % (R - 1))
for title, lps in (('pipeline, no shift', pipe),
                   ('stack alone, no shift', st),
                   ('pipeline, every question shifted 0.7 nat/level toward weaker', pipe - 0.7 * lev),
                   ('pipeline, shifted 0.7 nat/level toward stronger', pipe + 0.7 * lev),
                   ('pipeline, level B made 3x more likely, 5D 3x less', pipe + np.log(3.0) * (lev == 2) - np.log(3.0) * (lev == 8))):
    a, b = dev_score(lps, lab, False), dev_score(lps, lab, True)
    print(f'  {title:62s}: {a.mean():.4f} -> {b.mean():.4f}   ({b.mean() - a.mean():+.4f} +/- {ek._boot_se(dr, b - a, 500):.4f})')

t = np.load(os.path.join(OUT, f"{NAME.replace('_sim', '_simtest')}_qlogp_test_{TAG}.npz"))
key = 'stack_x_AB' if 'stack_x_AB' in t.files else 'stack_x_A'
sub = pd.read_csv(stacker.SAMPLE_SUB)
assert (t['qid'] == sub['question_id'].to_numpy()).all()
split = np.where(sub['question_id'].str.startswith('pub'), 'public', 'private')
pred0, pred1 = np.empty(len(sub), int), np.empty(len(sub), int)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
for s_ in ('public', 'private'):
    idx = np.flatnonzero(split == s_)
    perm = np.random.default_rng([7, 0]).permutation(len(idx))
    lp = t[key][idx]
    lpm, logu = prior_match(lp)
    pred0[idx[perm]] = ek.decode_balanced(lp[perm], per_level=40)
    pred1[idx[perm]] = ek.decode_balanced(lpm[perm], per_level=40)
    print(f'test {s_:7s}: log-weights per level {logu} | answers changed on {np.mean(pred0[idx] != pred1[idx]):.3f} of questions')
outp = os.path.join(HERE, 'candidates', f'candidate_{TAG}_{key}_priormatch.csv')
pd.DataFrame({'question_id': sub['question_id'], 'pred_rank': np.array(oppid.LEVELS)[pred1]}).to_csv(outp, index=False, lineterminator='\n')
print('wrote', outp, '| 40 per level per split:', all((np.bincount(pred1[split == s_], minlength=10) == 40).all() for s_ in ('public', 'private')))
