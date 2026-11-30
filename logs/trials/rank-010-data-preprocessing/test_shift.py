"""Where do test games differ from training? (rank-010 audit, part 9)

Part 6-7 of audit.txt showed two test-vs-train gaps: the target made the last move in
52.8% of test games (training 48.5-51.8% per level), and black's first move is in the
lower-left more often (6.9% vs 3.0-5.3%). Split both by HD tag and target colour, and
give a cluster-robust SE (questions are clusters: one player per question).
Run from Task2_Project/:  python -I -X utf8 logs\\trials\\rank-010-data-preprocessing\\test_shift.py
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from go_data import load_games  # noqa: E402
from preprocess import _game_stats  # noqa: E402

t = load_games('test')
ts = _game_stats('test', t)
t['last'] = ts['last_mover'].to_numpy()
t['ll'] = (ts['b_first_quad'] == 2).to_numpy().astype(float)
t['ur'] = (ts['b_first_quad'] == 0).to_numpy().astype(float)

g = load_games('train')
gs = _game_stats('train', g)
g['last'] = gs['last_mover'].to_numpy()
g['ll'] = (gs['b_first_quad'] == 2).to_numpy().astype(float)
g['ur'] = (gs['b_first_quad'] == 0).to_numpy().astype(float)


def cl_mean(d, col, cluster):
    """Mean and cluster-robust SE (clusters = questions or players)."""
    s = d.groupby(cluster)[col].agg(['sum', 'size'])
    m = s['sum'].sum() / s['size'].sum()
    r = s['sum'] - m * s['size']
    se = np.sqrt((r ** 2).sum()) / s['size'].sum()
    return m, se


print('%-28s %8s  %-15s %-15s %-15s' % ('subset', 'games', 'target last', 'B 1st lower-left', 'B 1st upper-right'))
rows = [('train all', g, 'player_id')]
for c in ('B', 'W'):
    rows.append(('train target %s' % c, g[g.color == c], 'player_id'))
rows.append(('test all', t, 'question_id'))
for hd in (0, 1):
    for c in ('B', 'W'):
        rows.append(('test HD[%d] target %s' % (hd, c), t[(t.hd == hd) & (t.color == c)], 'question_id'))
for name, d, cl in rows:
    out = []
    for col in ('last', 'll', 'ur'):
        m, se = cl_mean(d, col, cl)
        out.append('%.3f +- %.3f' % (m, se))
    print('%-28s %8d  %-15s %-15s %-15s' % (name, len(d), *out))
