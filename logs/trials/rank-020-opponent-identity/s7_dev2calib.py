"""Step 7: stage-F stack log-probs for the CALIB questions, from a stacker fitted on dev only.

Why: identity evidence is multiplied into the stack (final = stack_logp + LL). To choose how (A, B, both,
weights) without reading dev, calib needs honest stack predictions; the frozen final model was fitted on
dev + calib, so it cannot be used on calib. This is calib2dev with the roles swapped: same sources and
members as the frozen L1 model, same variant, lambda fixed at the frozen model's value (no inner CV).
Output: data/oppid/stack_dev2calib.npz  (logp [200, 400, 10], aligned with stacker.calib_draws()).
"""
import sys, os, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek, stacker as st

t0 = time.time()
m = st.load_model(os.path.join(st.STACK, 'final_l1_ord_tau_full_20261110.npz'))
sources, variant, lam = list(m['sources']), str(m['variant']), float(m['lam'])
print('sources', sources, 'variant', variant, 'lambda', lam, flush=True)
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
print(ek.format_result(res, 'stack fitted on dev -> calib (%s, lambda %g)' % (variant, lam)))
np.savez(os.path.join(ek.DATA, 'oppid', 'stack_dev2calib.npz'), logp=lp)
print('done', round(time.time() - t0), 's')
