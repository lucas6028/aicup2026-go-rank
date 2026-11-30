"""rank-028 post: stack log-probs for the CALIB questions from the TAG stack fitted on dev only. A parameterised copy
of rank-020 s7_dev2calib.py: the NEW frozen model (final_l1_ord_tau_full_<TAG>.npz; its members restored from the
model), same sources and variant, lambda fixed at that model's value (no inner CV), fitted on the 200 dev draws and
applied to stacker.calib_draws() (R=200, seed 0).
    python -X utf8 logs/trials/rank-028-permove-d20/post/dev2calib.py TAG
Output: data/oppid/stack_dev2calib_<TAG>.npz  (logp [200, 400, 10]); refuses to overwrite it.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import stacker as st  # noqa: E402

TAG = sys.argv[1]
# The project's L-BFGS-B cap is 500 iterations (rank-017 notes 14:15). The frozen s7 fit converged at 479; the 3-member
# dry run stopped at the cap (ok False). Pre-registered (rank-028 notes 4c): this fit runs to convergence, up to the
# original 2000, which leaves a fit that already converges under 500 unchanged.
st.OPT['maxiter'] = 2000
OUT =os.path.join(ek.DATA, 'oppid', 'stack_dev2calib_%s.npz' % TAG)
if os.path.exists(OUT):
    sys.exit('REFUSED: %s exists; dev2calib.py never overwrites' % os.path.relpath(OUT, st.ROOT))
t0 = time.time()
m = st.load_model(os.path.join(st.STACK, 'final_l1_ord_tau_full_%s.npz' % TAG))
for sp in ('dev', 'calib'):
    st.verify_files(m, sp)                     # every member file unchanged since the TAG model was frozen
sources, variant, lam = list(m['sources']), str(m['variant']), float(m['lam'])
print('sources', sources, 'variant', variant, 'lambda', lam, flush=True)
print('members', {s: st.SOURCES[s]['members'] for s in sources if 'members' in st.SOURCES[s]}, flush=True)
qd = st.qset_from_draws(ek.make_draws('dev'), 'dev', sources, 'dev')
qc = st.calib_set(sources)
assert qd['names'] == qc['names'] and not (set(qd['pid']) & set(qc['pid']))
cols, names = st._cols(qd['names'], list(m.get('drop', [])) or None)
assert names == list(m['names'])
X = qd['X'][:, cols]
mu, sd = st.standardiser(X)
th = st.fit((X - mu) / sd, qd['y'], qd['n'], variant, lam)
print('fit', st.LAST_FIT, round(time.time() - t0), 's', flush=True)
lp = st.predict(th, (qc['X'][:, cols] - mu) / sd, qc['n'], variant).reshape(qc['R'], qc['Q'], st.K)
d = st.calib_draws()
res = ek.evaluate_questions(lp, 'calib', d)
print(ek.format_result(res, 'stack %s fitted on dev -> calib (%s, lambda %g)' % (TAG, variant, lam)))
np.savez(OUT, logp=lp)
print('wrote', os.path.relpath(OUT, st.ROOT), 'done', round(time.time() - t0), 's')
