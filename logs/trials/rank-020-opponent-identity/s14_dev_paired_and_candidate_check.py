"""Step 14: (1) paired dev difference pipeline - stack from the saved dev evidence (no new read: same numbers as
final_dev.txt, plus a player-bootstrap SE of the difference); (2) format check of the candidate files.

    s14_dev_paired_and_candidate_check.py <params name, e.g. ens_sim_nbq> <candidate tag>
"""
import sys, os, json, hashlib
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

NAME, TAG = sys.argv[1], sys.argv[2]
OUT = os.path.join(oppid.DATA, 'oppid')
Pj = json.load(open(os.path.join(HERE, f's5_params_{NAME}.json')))
z = np.load(os.path.join(OUT, f'{NAME}_LL_dev.npz'))
LLa, LLb = z['LLa'], z['LLb']
R = LLa.shape[0]
d = ek.make_draws('dev', R=200)
dr = dict(pid=d['pid'][:R], label=d['label'][:R], n=d['n'][:R])
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]
pipe = st + LLa + (LLb if Pj.get('use_b', True) else 0)


def per_q(ql):
    pq = np.empty(ql.shape[:2])
    for r in range(R):
        perm = np.random.default_rng([7, r]).permutation(ql.shape[1])
        pred = np.empty(ql.shape[1], int)
        pred[perm] = ek.decode_balanced(ql[r][perm])
        pq[r] = ek.per_question_score(pred, dr['label'][r])
    return pq


a, b = per_q(st), per_q(pipe)
se = ek._boot_se(dict(pid=dr['pid'], label=dr['label']), b - a, 1000)
print(f'dev draws 0-{R - 1}: stack {a.mean():.4f}  pipeline {b.mean():.4f}  difference {b.mean() - a.mean():+.4f} +/- {se:.4f} (paired player bootstrap, 1000 resamples)')
dq = (b - a)
print(f'questions better {np.mean(dq > 0):.3f}  worse {np.mean(dq < 0):.3f}  same {np.mean(dq == 0):.3f}')

sub = pd.read_csv(stacker.SAMPLE_SUB)
for vn in ('stack_x_A', 'stack_x_AB'):
    p = os.path.join(HERE, 'candidates', f'candidate_{TAG}_{vn}.csv')
    if not os.path.exists(p):
        continue
    c = pd.read_csv(p)
    ok = len(c) == 800 and list(c.columns) == list(sub.columns) and (c['question_id'] == sub['question_id']).all() and c['pred_rank'].isin(oppid.LEVELS).all()
    pub = c[c['question_id'].str.startswith('pub')]['pred_rank'].value_counts(); prv = c[c['question_id'].str.startswith('priv')]['pred_rank'].value_counts()
    bal = (pub == 40).all() and (prv == 40).all() and len(pub) == 10 and len(prv) == 10
    sha = hashlib.sha256(open(p, 'rb').read()).hexdigest()
    print(f'{os.path.basename(p)}: 800 rows / columns / order / labels OK: {bool(ok)}; 40 per level per split: {bool(bal)}; sha256 {sha[:16]}')
    for ref, nm in (('2026-11-10_2053_rank_l1-engine8-full.csv', 'S009 (frozen L1 stack)'), ('2026-11-10_2329_rank_a10-v3-full.csv', 'S010 (leaderboard entry)')):
        r = pd.read_csv(os.path.join(HERE, '..', '..', 'submissions', ref))
        lv = {l: i for i, l in enumerate(oppid.LEVELS)}
        dd = (c['pred_rank'].map(lv) - r.iloc[:, 1].map(lv)).abs()
        pubm = c['question_id'].str.startswith('pub')
        print(f'    vs {nm}: differs on {np.mean(dd > 0):.3f} of all questions, public {np.mean(dd[pubm] > 0):.3f} ({int((dd[pubm] > 0).sum())} of 400; by >= 2 levels {int((dd[pubm] >= 2).sum())})')
