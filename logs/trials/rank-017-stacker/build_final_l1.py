"""STAGE F step 8 (leader, after A13.1 PASS): V3 ord_tau fit (c) on dev + calib with the full list, freeze (A13.2: all 4 splits),
write the test candidate. No dev score, no holdout. Run from Task2_Project/:
    python -X utf8 logs/trials/rank-017-stacker/build_final_l1.py"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

TAG = 'l1_ord_tau_full_20261110'
SOURCES = ['cnn', 'humansl', 'engine8', 'permove', 'permove_opp', 'hand', 'spread8']
st.SOURCES['cnn']['members'] = ['data/preds/cnn_v2/cnn_v2_{split}.npz', 'data/preds/cnn_v2b/cnn_v2b_{split}.npz']
st.SOURCES['permove']['members'] = ['data/preds/permove/permove_{split}.npz', 'data/preds/permove/permove_pc_{split}.npz']
st.SOURCES['permove_opp']['members'] = ['data/preds/permove/permove_pc_opp_{split}.npz',
                                        'data/preds/permove/permove_opp_{split}.npz']
OUT = os.path.join(st.TRIAL, 'candidates_final')
os.makedirs(OUT, exist_ok=True)

model = st.final(SOURCES, 'ord_tau', TAG, write_test=False)          # freeze_files raises unless all 4 splits exist
csv = st.write_candidate(model, TAG, out_dir=OUT)
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()   # noqa: E731
print('MODEL %s sha256 %s' % (os.path.relpath(model, st.ROOT), sha(model)))
print('CSV   %s sha256 %s' % (os.path.relpath(csv, st.ROOT), sha(csv)))
