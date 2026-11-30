"""rank-008: what share of the pilot's held-out games were in the CNN's training split?

rank-001's val split = first 100k rows of sample(frac=1, random_state=42) over the concatenated
train_*.csv in sorted-glob order (same as src/rank_logits.py load_val). Every other game was trained on.

Usage (from Task2_Project/): python -I -X utf8 logs\trials\rank-008-humansl-pilot\cnn_seen_share.py [--per-level 40]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ap = argparse.ArgumentParser()
ap.add_argument('--per-level', type=int, default=40)
args = ap.parse_args()
files = sorted(glob.glob(os.path.join(PROJ, 'tutorial', 'training', 'train_*.csv')))
lens = [len(pd.read_csv(f, usecols=['rank'])) for f in files]
start = dict(zip([os.path.splitext(os.path.basename(f))[0] for f in files], np.cumsum([0] + lens[:-1])))
order = pd.DataFrame(index=np.arange(sum(lens))).sample(frac=1.0, random_state=42).index.to_numpy()
is_val = np.zeros(sum(lens), bool)
is_val[order[:100_000]] = True
q = pd.read_csv(os.path.join(PROJ, 'logs', 'trials', 'rank-007-heldout-questions', 'heldout_questions.csv'))
q = q[q['order'] < args.per_level]
refs = [s.rsplit(':', 1) for g in q['games'] for s in g.split(';')]
idx = np.array([start[st] + int(r) for st, r in refs])
print('pilot (%d per level): %d games, %.1f%% in the CNN training split, %.1f%% in its val split'
      % (args.per_level, len(idx), 100 * (~is_val[idx]).mean(), 100 * is_val[idx].mean()))
