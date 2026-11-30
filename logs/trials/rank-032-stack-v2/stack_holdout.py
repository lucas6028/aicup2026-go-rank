"""rank-032: the TAG stack's log-probs for the holdout draws (LABEL-FREE: nothing is scored; the holdout read is r32.py).
    python -X utf8 logs/trials/rank-032-stack-v2/stack_holdout.py TAG
As rank-020 s5 wrote stack_holdout_l1.npz for the frozen model: final_l1_ord_tau_full_<TAG>.npz (fitted on dev + calib)
applied to ek.make_draws('holdout', R=200). Output data/oppid/stack_holdout_<TAG>.npz (logp [200, Q, 10]).
With TAG = 20261110 it re-derives the frozen stack's file and compares (regression; writes nothing).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import stacker as st  # noqa: E402

TAG = sys.argv[1]
OUT = os.path.join(ek.DATA, 'oppid', 'stack_holdout_%s.npz' % TAG)
if TAG != '20261110' and os.path.exists(OUT):
    sys.exit('REFUSED: %s exists' % OUT)
m = st.load_model(os.path.join(st.STACK, 'final_l1_ord_tau_full_%s.npz' % TAG))
st.verify_files(m, 'holdout')
d = ek.make_draws('holdout', R=200)
qs = st.qset_from_draws(d, 'holdout', m['sources'], 'holdout')
lp = st.apply(m, qs['X'][:, m['cols']], qs['n']).reshape(qs['R'], qs['Q'], st.K)
if TAG == '20261110':
    ref = np.load(os.path.join(ek.DATA, 'oppid', 'stack_holdout_l1.npz'))['logp']
    print('regression against stack_holdout_l1.npz: shape %s vs %s, max abs diff %.3g' % (lp.shape, ref.shape, np.abs(lp - ref).max()))
else:
    np.savez(OUT, logp=lp)
    print('wrote %s %s (label-free)' % (os.path.relpath(OUT, st.ROOT), lp.shape))
