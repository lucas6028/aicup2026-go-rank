"""rank-028 post, DRY RUN ONLY: the fake member was calibrated from copies of the Kaggle 10x128 feature files, so its
contract files must reproduce the frozen permove_* / permove_opp_* files (validates post_calib.sh end to end).

    python -X utf8 logs/trials/rank-028-permove-d20/post/dry_compare_member.py permove_d20dry
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402

TAG = sys.argv[1]
D = os.path.join(ek.DATA, 'preds', 'permove')
cn, co = (json.load(open(os.path.join(D, '%s_calibration.json' % t))) for t in (TAG, 'permove'))
for v in ('gen', 'disc', 'both'):
    print('calibrator %-4s %s: a %.6g c %.6g ce %.6f | permove: a %.6g c %.6g ce %.6f | max |b diff| %.2g' % (
        v, TAG, cn[v]['a'], cn[v]['c'], cn[v]['ce'], co[v]['a'], co[v]['c'], co[v]['ce'],
        np.abs(np.subtract(cn[v]['b'], co[v]['b'])).max()))
worst = 0.0
for new, old in ((TAG, 'permove'), (TAG + '_opp', 'permove_opp')):
    for s in ('dev', 'calib', 'test', 'holdout'):
        a, b = np.load(os.path.join(D, '%s_%s.npz' % (new, s))), np.load(os.path.join(D, '%s_%s.npz' % (old, s)))
        same_g = np.array_equal(a['gid'], b['gid'])
        dl = float(np.abs(a['logp'] - b['logp']).max()) if same_g else float('nan')
        worst = max(worst, dl) if same_g else float('inf')
        print('%-22s vs %-20s gids identical %s (%d) | max |logp diff| %.3g' % (
            '%s_%s' % (new, s), '%s_%s' % (old, s), same_g, len(a['gid']), dl))
print('fake member reproduces the frozen 10x128 files: worst max |logp diff| %.3g -> %s' % (
    worst, 'OK' if worst < 1e-4 else 'DIFFERENT (inspect)'))
