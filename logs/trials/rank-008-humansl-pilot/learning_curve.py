"""rank-008 diagnostic: is the primary humanSL LR limited by the number of calibration questions?

Same features and model as score_pilot.py's primary line (full curve + overall level, StandardScaler +
multinomial LR, C=1). In each of the 5 player-disjoint CV folds, the LR is fit on a stratified random
subset of the training fold (80 / 160 / 240 / all ~320 questions) and scored on the full held-out fold.
5 seeds per size. Still rising at 320 -> more calibration questions would help.

Usage (from Task2_Project/; needs scikit-learn):
    ..\\Task1_Project\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-008-humansl-pilot\\learning_curve.py logs\\trials\\rank-008-humansl-pilot\\pilot_pl40_m20.npz
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), 'src'))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rank_aggregate import GAIN, K, balanced     # noqa: E402
from score_pilot import curves                   # noqa: E402


def main():
    d = np.load(sys.argv[1], allow_pickle=False)
    y = d['labels'].astype(int)
    S, _ = curves(d)
    X = np.column_stack([S - S.mean(1, keepdims=True), S.mean(1)])
    print('learning curve, primary humanSL LR, %d questions, 5-fold CV x 5 seeds' % len(y))
    for size in (80, 160, 240, None):
        res = {'argmax': [], 'balanced': []}
        for seed in range(5):
            P = np.zeros((len(y), K))
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                sub = tr if size is None else train_test_split(tr, train_size=size, stratify=y[tr],
                                                                random_state=seed)[0]
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)).fit(X[sub], y[sub])
                P[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
            res['argmax'].append(GAIN[P.argmax(1), y].mean())
            res['balanced'].append(GAIN[balanced(P, np.zeros(len(y), int)), y].mean())
        print('  train %-4s questions: argmax %.4f (seed sd %.4f)  balanced %.4f (seed sd %.4f)'
              % (size or '~320', np.mean(res['argmax']), np.std(res['argmax']),
                 np.mean(res['balanced']), np.std(res['balanced'])))


if __name__ == '__main__':
    main()
