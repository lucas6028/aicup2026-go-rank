"""rank-028 post: fit (c) of the stack with MEMBER as a third per-move member, frozen under a NEW tag. A parameterised
copy of rank-017 build_final_l1.py: same sources, variant (ord_tau), procedure (stacker.final: 200 dev + 200 calib
draws, inner-CV lambda, freeze with SHA-256 of every member file on all 4 splits); members = the frozen lists with
MEMBER appended to permove and MEMBER_opp to permove_opp (members.py). No dev score, no holdout. Run from Task2_Project/:
    python -X utf8 logs/trials/rank-028-permove-d20/post/build_final.py TAG MEMBER
Writes data/stack/final_l1_ord_tau_full_<TAG>.npz, data/stack/test_qlogp_<TAG>.npz and the stack-alone balanced csv
logs/trials/rank-028-permove-d20/candidates/candidate_l1_ord_tau_full_<TAG>.csv (not a submission). Refuses to
overwrite any of them, and checks that the new manifest keeps every frozen file record unchanged.
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import members as mb  # noqa: E402

st = mb.st
TAG, MEMBER = sys.argv[1], sys.argv[2]
assert TAG.replace('_', '').isalnum() and TAG != '20261110', TAG
MODEL_TAG = 'l1_ord_tau_full_' + TAG
OUT = os.path.normpath(os.path.join(HERE, '..', 'candidates'))
outs = [os.path.join(st.STACK, 'final_%s.npz' % MODEL_TAG), os.path.join(st.STACK, 'test_qlogp_%s.npz' % TAG),
        os.path.join(OUT, 'candidate_%s.csv' % MODEL_TAG)]
for f in outs:
    if os.path.exists(f):
        sys.exit('REFUSED: %s exists; build_final.py never overwrites' % os.path.relpath(f, st.ROOT))
t0 = time.time()
mem = mb.apply(MEMBER)
for s in mem:
    print('members of %s: %s' % (s, mem[s]))
miss = [f for s in mb.SOURCES for sp in st.FREEZE_SPLITS for f in st.source_files(s, sp) if not os.path.exists(f)]
assert not miss, 'files missing before the fit (freeze would refuse after it): %s' % miss
os.makedirs(OUT, exist_ok=True)

model = st.final(mb.SOURCES, 'ord_tau', MODEL_TAG, write_test=False)
csv = st.write_candidate(model, MODEL_TAG, out_dir=OUT, qlogp_tag=TAG)

# manifest check: every frozen record unchanged; the only additions are MEMBER's files in permove / permove_opp
new = json.loads(str(np.load(model)['files']))
old = json.loads(str(np.load(mb.FROZEN)['files']))
add = mb.member_files(MEMBER)
for s in mb.SOURCES:
    for sp in st.FREEZE_SPLITS:
        o, n = {tuple(r) for r in old[s][sp]}, {tuple(r) for r in new[s][sp]}
        assert o <= n, 'frozen file changed: %s %s %s' % (s, sp, sorted(o - n))
        extra = sorted(r[0].replace('\\', '/') for r in n - o)
        assert extra == ([add[s].format(split=sp)] if s in add else []), (s, sp, extra)
assert json.loads(str(np.load(model)['members'])) == mem
z = np.load(model)
print('manifest check OK: frozen records unchanged, added %s' % sorted(add.values()))
print('lambda %g alpha %.4f (frozen: lambda 1e-04 alpha 0.0352) | %.0f s' % (float(z['lam']), float(z['alpha']),
                                                                          time.time() - t0))
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()   # noqa: E731
for p in (model, os.path.join(st.STACK, 'test_qlogp_%s.npz' % TAG), csv):
    print('%-5s %s sha256 %s' % ('OUT', os.path.relpath(p, st.ROOT), sha(p)))
