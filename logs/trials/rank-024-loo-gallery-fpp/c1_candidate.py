"""rank-024 c1: write a test candidate (label-free): expected-score decoding of stack + A + B, no balance constraint.

    c1_candidate.py <name> A=<npz with qid, LLa> B=<npz with LLb, pid> [B=<another>] [stack=<qlogp npz with qid, stack>] [cmp=<csv>]

Default stack: the frozen L1 stage-F stack (the base of S009 / S013 / S014), read from rank-020's qlogp file.
Writes logs/trials/rank-024-loo-gallery-fpp/candidates/candidate_<name>.csv in the order of the sample submission.
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402

name = sys.argv[1]
kv = [a.split('=', 1) for a in sys.argv[2:]]
A = [v for k, v in kv if k == 'A'][0]
Bs = [v for k, v in kv if k == 'B']
stackf = ([v for k, v in kv if k == 'stack'] or [os.path.join(oppid.DATA, 'oppid', 'idc_final_qlogp_test_20261111_idc_allgal.npz')])[0]
cmps = [v for k, v in kv if k == 'cmp']
st = np.load(stackf)
qid = st['qid']
lp = st['stack'].astype(np.float64)
lp = lp - np.logaddexp.reduce(lp, 1, keepdims=True)


def aligned(z, arr):
    """rows of `arr` re-ordered to the stack file's question order (files keep their own order)."""
    q = np.asarray(z['pid'] if 'pid' in z.files else z['qid']).ravel()
    ix = pd.Index(q).get_indexer(qid)
    assert len(q) == len(qid) and (ix >= 0).all() and len(set(ix)) == len(qid), 'question ids do not match the stack file'
    return arr[ix]


za = np.load(A)
lp = lp + aligned(za, za['LLa'])
for b in Bs:
    zb = np.load(b)
    lp = lp + aligned(zb, zb['LLb'])
pred = ek.decode_expscore(lp)
sample = pd.read_csv(os.path.join(oppid.ROOT, 'tutorial', 'tests', 'sample_submission_rank.csv'))
out = pd.DataFrame({'question_id': qid, 'pred_rank': np.array(ek.LEVELS)[pred]}).set_index('question_id').reindex(sample['question_id']).reset_index()
assert len(out) == 800 and out['pred_rank'].notna().all() and (out['question_id'] == sample['question_id']).all()
os.makedirs(os.path.join(HERE, 'candidates'), exist_ok=True)
path = os.path.join(HERE, 'candidates', 'candidate_%s.csv' % name)
out.to_csv(path, index=False, lineterminator='\n')
e = ek.expected_score_matrix(lp)
print('wrote', path, '| sha256', hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16])
print('answers per level (D..6D):', out['pred_rank'].value_counts().reindex(ek.LEVELS).fillna(0).astype(int).tolist(),
      '| self-estimated expected score %.4f' % e[np.arange(len(e)), pred].mean())
pub = out['question_id'].str.startswith('pub').to_numpy()
lev = {l: i for i, l in enumerate(ek.LEVELS)}
for c in cmps:
    o = pd.read_csv(c)
    assert (o['question_id'] == out['question_id']).all()
    d = out['pred_rank'].map(lev).to_numpy() - o['pred_rank'].map(lev).to_numpy()
    print('vs %s: differs on %d public / %d private questions; by one level %d, by more %d' % (
        os.path.basename(c), (d[pub] != 0).sum(), (d[~pub] != 0).sum(), (np.abs(d) == 1).sum(), (np.abs(d) > 1).sum()))
