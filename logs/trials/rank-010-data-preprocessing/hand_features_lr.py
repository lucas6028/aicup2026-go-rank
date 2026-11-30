"""How far do the audit's simple per-game signals go on their own? (rank-010 audit, part 10)

Per question (rank-007 held-out set: 5,141 questions, one player each, test-like game
counts), average the per-game statistics from preprocess._game_stats, then fit a
multinomial logistic regression with 5-fold CV over questions. Every question is a
different player, so the CV is player-disjoint. Flat class priors (class_weight balanced),
and scores are averaged with equal weight per level, as on a balanced test set.

Run from Task2_Project/ with the Task 1 venv (it has scikit-learn):
    ..\\Task1_Project\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-010-data-preprocessing\\hand_features_lr.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from go_data import LEVELS, load_games  # noqa: E402
from preprocess import HELDOUT_CSV, _game_stats  # noqa: E402

GAIN = np.array([[1.0 if p == t else (np.exp(-1) if abs(p - t) == 1 else 0.0) for t in range(10)]
                 for p in range(10)])

g = load_games('train')
s = _game_stats('train', g)
s['n_moves'] = g['n_moves'].to_numpy()
s['n_captured'] = g['n_captured'].to_numpy()
for i, k in enumerate(['4-4', '3-4', '3-3']):
    s['first_' + k] = (s['first_kind'] == i).astype(float)
s['quad_ur'] = (s['b_first_quad'] == 0).astype(float)
s['quad_lr'] = (s['b_first_quad'] == 3).astype(float)
feats = ['own_line1', 'own_line2', 'own_dist', 'own_far', 'last_mover', 'n_moves', 'n_captured',
         'first_4-4', 'first_3-4', 'first_3-3', 'quad_ur', 'quad_lr']
key = {(lv, int(r)): i for i, lv, r in zip(g['gid'], g['level'], g['row'])}

h = pd.read_csv(HELDOUT_CSV, dtype={'player_id': str})
X = np.zeros((len(h), len(feats)))
for qi, refs in enumerate(h['games']):
    idx = [key[(st[len('train_'):], int(r))] for st, r in (x.rsplit(':', 1) for x in refs.split(';'))]
    X[qi] = s.loc[idx, feats].mean().to_numpy()
y = h['label'].to_numpy()


def macro(pred):
    return np.mean([GAIN[pred[y == c], c].mean() for c in range(10)])


def cv(cols, seed=0):
    P = np.zeros((len(y), 10))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight='balanced'))
        m.fit(X[tr][:, cols], y[tr])
        P[te] = m.predict_proba(X[te][:, cols])
    return macro(P.argmax(1)), macro((P @ GAIN.T).argmax(1))


print('questions %d, per level %s' % (len(y), np.bincount(y).tolist()))
print('%-40s %8s %8s' % ('features (per-question means)', 'argmax', 'expscore'))
print('%-40s %8.3f %8s' % ('always A', macro(np.full(len(y), 3)), '-'))
sets = [('all 12', list(range(len(feats)))),
        ('line1, line2, dist, far', [0, 1, 2, 3]),
        ('length only', [5]),
        ('all but length', [i for i in range(len(feats)) if i != 5]),
        ('all but orientation (quad_*)', list(range(10)))]
for name, cols in sets:
    r = [cv(cols, seed) for seed in range(3)]
    print('%-40s %8.3f %8.3f   (3 CV seeds: %s)' % (name, np.mean([a for a, _ in r]), np.mean([b for _, b in r]),
                                                   ' '.join('%.3f' % a for a, _ in r)))
