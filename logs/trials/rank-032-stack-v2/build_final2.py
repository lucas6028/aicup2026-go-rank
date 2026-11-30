"""rank-032: fit (c) of a stack variant of spec.py, frozen under the variant name. A copy of rank-028 post/build_final.py
(stacker.final: 200 dev + 200 calib draws, inner-CV lambda, SHA-256 of every member file on all 4 splits).
    python -X utf8 logs/trials/rank-032-stack-v2/build_final2.py VARIANT
Writes data/stack/final_l1_ord_tau_full_<V>.npz, data/stack/test_qlogp_<V>.npz and a stack-alone balanced csv in the
candidates/ folder of this trial (NOT a submission). Never overwrites. Checks that every frozen file record is unchanged.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import spec  # noqa: E402

st = spec.st
V = sys.argv[1]
MODEL_TAG = 'l1_ord_tau_full_' + V
OUT = os.path.join(HERE, 'candidates')
outs = [os.path.join(st.STACK, 'final_%s.npz' % MODEL_TAG), os.path.join(st.STACK, 'test_qlogp_%s.npz' % V),
        os.path.join(OUT, 'candidate_%s.csv' % MODEL_TAG)]
for f in outs:
    if os.path.exists(f):
        sys.exit('REFUSED: %s exists; build_final2.py never overwrites' % os.path.relpath(f, st.ROOT))
t0 = time.time()
mem = spec.apply(V)
srcs = spec.sources(V)
print('sources', srcs)
for s in mem:
    print('members of %s: %s' % (s, mem[s]))
assert not spec.check_files(V)
os.makedirs(OUT, exist_ok=True)
model = st.final(srcs, 'ord_tau', MODEL_TAG, write_test=False)
csv = st.write_candidate(model, MODEL_TAG, out_dir=OUT, qlogp_tag=V)
new = json.loads(str(np.load(model)['files']))
old = json.loads(str(np.load(spec.FROZEN)['files']))
for s in spec.BASE:
    for sp in st.FREEZE_SPLITS:
        o, n = {tuple(r) for r in old[s][sp]}, {tuple(r) for r in new[s][sp]}
        assert o <= n, 'frozen file changed: %s %s %s' % (s, sp, sorted(o - n))
z = np.load(model)
print('manifest check OK: every frozen file record unchanged; sources added: %s' % [s for s in srcs if s not in spec.BASE])
print('lambda %g alpha %.4f (frozen: lambda 1e-04 alpha 0.0352) | F = %d | %.0f s' % (
    float(z['lam']), float(z['alpha']), len(z['names']), time.time() - t0))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()   # noqa: E731
for p in (model, os.path.join(st.STACK, 'test_qlogp_%s.npz' % V), csv):
    print('OUT   %s sha256 %s' % (os.path.relpath(p, st.ROOT), sha(p)))
