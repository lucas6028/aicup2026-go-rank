"""rank-028 post: turn a stacker test_qlogp file (qid, logp) into the stack file the candidate writer reads (qid, stack),
in the question order of the frozen pipeline's file data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz.

    python -X utf8 logs/trials/rank-028-permove-d20/post/adapter.py <test_qlogp npz> <out npz>

Checks: 800 unique qids, the same set as the idc file, the input in the sample-submission order (as stacker.write_candidate
writes it), finite logp [800, 10]. Refuses to overwrite <out>. For the frozen test_qlogp_l1_ord_tau_full_20261110.npz it
also confirms that the adapted stack equals the idc file's 'stack' exactly.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
if os.path.exists(out):
    sys.exit('REFUSED: %s exists; adapter.py never overwrites' % out)
idc = np.load(os.path.join(ek.DATA, 'oppid', 'idc_final_qlogp_test_20261111_idc_allgal.npz'))
z = np.load(src)
q, lp = np.asarray(z['qid']).astype(str), np.asarray(z['logp'], np.float64)
sample = pd.read_csv(os.path.join(ek.ROOT, 'tutorial', 'tests', 'sample_submission_rank.csv'))
assert lp.shape == (800, 10) and np.isfinite(lp).all(), lp.shape
assert len(set(q)) == 800 and set(q) == set(idc['qid'].astype(str)), 'qids differ from the idc file'
assert (q == sample['question_id'].to_numpy().astype(str)).all(), 'input not in sample order'
ix = pd.Index(q).get_indexer(idc['qid'].astype(str))
assert (ix >= 0).all() and len(set(ix)) == 800
qid, stack = q[ix], lp[ix]
assert (qid == idc['qid'].astype(str)).all()
print('aligned %s to the idc qid order (identity permutation: %s)' % (os.path.basename(src), bool((ix == np.arange(800)).all())))
if os.path.basename(src) == 'test_qlogp_l1_ord_tau_full_20261110.npz':
    same = np.array_equal(stack, idc['stack'])
    print('frozen stack == idc stack exactly: %s (max abs diff %.3g)' % (same, np.abs(stack - idc['stack']).max()))
    assert same
else:
    d = np.abs(stack - idc['stack']).max()
    print('max abs difference to the frozen stack (idc file): %.4g' % d)
np.savez(out, qid=qid, stack=stack)
print('wrote', out)
