"""rank-031: the pre-registered calib gate (notes.md section 3), read from score_a.py's output.

    gate_decide.py <tag>      exit 0 = PASS, 3 = FAIL

Pass: stack x A with weights (1, 1) on calib has CE <= 0.8141 and expected score >= 0.7733 (e2dp: 0.8191 / 0.7733).
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1]
txt = open(os.path.join(HERE, '%s_calib_score.txt' % tag), encoding='utf-8', errors='replace').read()
new = txt.split('LL_calib_%s.npz' % tag)[-1]
m = re.search(r'stack x A  \(1, 1\)\s+([0-9.]+) \+- [0-9.]+ \| CE ([0-9.]+)', new)
assert m, 'no stack x A (1, 1) line for %s' % tag
score, ce = float(m.group(1)), float(m.group(2))
ok = ce <= 0.8141 and score >= 0.7733
print('calib gate %s: stack x A (1, 1) expected score %.4f (bar >= 0.7733), CE %.4f (bar <= 0.8141) -> %s' % (tag, score, ce, 'PASS' if ok else 'FAIL'))
sys.exit(0 if ok else 3)
