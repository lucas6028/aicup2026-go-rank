"""rank-014 dev signal check: per-question multinomial LR on mean humanSL features, player-grouped 5-fold CV.

Questions come from evalkit's cached dev draws (pool core, R draws). A question's features = mean of its games'
feat[:12] (mean logP x6, top-match x6). For each fold the LR is fitted on the questions of the other folds'
players (all draws) and predicts the held-out fold's questions; the out-of-fold question log-probs of all draws
go through ek.evaluate_questions (balanced = primary). Nothing is tuned: one config per run, each logged.

Run from Task2_Project/:
  ..\\Task1_Project\\.venv\\Scripts\\python.exe -X utf8 logs\\trials\\rank-014-humansl-features\\dev_cv.py --C 1.0 --R 50
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))
import evalkit as ek                                  # noqa: E402
from sklearn.linear_model import LogisticRegression    # noqa: E402
from sklearn.preprocessing import StandardScaler       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--C', type=float, default=1.0)
ap.add_argument('--R', type=int, default=50, help='draws used (first R of the cached dev draws)')
ap.add_argument('--cols', default='0:12')
args = ap.parse_args()

z = np.load(os.path.join(PROJ, 'data', 'humansl', 'humansl_dev.npz'))
gid, feat = z['gid'], z['feat']
a, b = map(int, args.cols.split(':'))
feat = feat[:, a:b]
order = np.argsort(gid)
gid, feat = gid[order], feat[order]

draws = ek.make_draws('dev', R=200, seed=0, pool='core')
R = min(args.R, draws['label'].shape[0])
Q = draws['label'].shape[1]
X = np.zeros((R, Q, feat.shape[1]), np.float32)
for r in range(R):
    for q, gs in enumerate(ek.draw_questions(draws, r)):
        X[r, q] = feat[np.searchsorted(gid, gs)].mean(0)
y = draws['label'][:R]
pid = draws['pid'][:R]
folds = ek.player_folds('dev', 5, 0).set_index('player_id')['fold']
fq = np.vectorize(folds.get)(pid)
oof = np.zeros((R, Q, 10), np.float32)
for f in range(5):
    tr, te = fq != f, fq == f
    sc = StandardScaler().fit(X[tr])
    lr = LogisticRegression(C=args.C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
    p = lr.predict_log_proba(sc.transform(X[te]))
    full = np.full((te.sum(), 10), -30.0, np.float32)
    full[:, lr.classes_] = p
    oof[te] = full
# evalkit scores all draws of the cached set; restrict by building a sub-dict
sub = dict(draws)
sub['pid'], sub['label'], sub['n'] = draws['pid'][:R], draws['label'][:R], draws['n'][:R]
sub['goff'] = draws['goff'][:R + 1]
sub['gids'] = draws['gids'][:draws['goff'][R]]
res = ek.evaluate_questions(oof, 'dev', sub)
print('pools sha', ek.pools_sha()[:12], '| R=%d Q=%d mean games %.1f | cols %s C=%g' % (R, Q, res['mean_games'], args.cols, args.C))
print(ek.format_result(res, 'humanSL mean-feature LR, player-grouped 5-fold'))
