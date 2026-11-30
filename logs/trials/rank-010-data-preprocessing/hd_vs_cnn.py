"""Does the HD[1] tag on test games go with a different predicted level? (rank-010 audit, part 8)

Training SGFs never carry HD, so the CNN can't use it. If HD[1] games of the same player
look stronger or weaker to the CNN than that player's HD[0] games, HD[1] shifts the board
content (komi / handicap conditions) and is a confound; if HD[1] questions are predicted at
a different level overall, HD may carry level information.

Uses the S002 per-game logits saved in rank-003 (same game order as data/test_games.csv).
Run from Task2_Project/:  python -I -X utf8 logs\\trials\\rank-010-data-preprocessing\\hd_vs_cnn.py
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
from go_data import LEVELS, load_games  # noqa: E402

t = load_games('test')
z = np.load(os.path.join(ROOT, 'logs', 'trials', 'rank-003-aggregation-rules', 'rank_logits_test.npz'))
assert list(z['qids']) == list(dict.fromkeys(t['question_id']))
lg = z['logits'].astype(np.float64)
lp = lg - np.log(np.exp(lg - lg.max(1, keepdims=True)).sum(1, keepdims=True)) - lg.max(1, keepdims=True)
t['exp_level'] = (np.exp(lp) * np.arange(len(LEVELS))).sum(1)   # expected level index per game, 0 = D ... 9 = 6D
t['hd1'] = t['hd'] == 1

print('games: HD[1] %d, HD[0] %d' % (t.hd1.sum(), (~t.hd1).sum()))
print('mean expected level per game: HD[1] %.3f | HD[0] %.3f' % (t.exp_level[t.hd1].mean(), t.exp_level[~t.hd1].mean()))

# within the same question (same player, same colour): HD[1] games minus HD[0] games
d = t.groupby(['question_id', 'hd1'])['exp_level'].mean().unstack().dropna()
diff = d[True] - d[False]
print('within mixed questions (%d): HD[1] minus HD[0] = %+.3f levels (SE %.3f)' % (
    len(diff), diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff))))

# question level: per-question answer (logprob-argmax, the S002 rule) against the question's HD[1] share
q = t.groupby('question_id').agg(hd1=('hd1', 'mean'))
ans = np.array([lp[(t['question_id'] == qid).to_numpy()].mean(0).argmax() for qid in q.index])
q['answer'] = ans
for lo, hi, name in ((0, 0, 'no HD[1]'), (1e-9, 0.5, 'up to half HD[1]'), (0.5 + 1e-9, 1, 'over half HD[1]')):
    s = q[(q.hd1 >= lo) & (q.hd1 <= hi)]
    print('questions with %-17s n=%3d  mean answer %.2f  answers %s' % (
        name, len(s), s.answer.mean(), np.bincount(s.answer, minlength=10).tolist()))
from scipy.stats import spearmanr  # noqa: E402
print('Spearman(question HD[1] share, S002 answer level) = %.3f' % spearmanr(q.hd1, q.answer)[0])
for c in ('B', 'W'):
    s = t[t.color == c]
    print('target %s: HD[1] share %.3f' % (c, s.hd1.mean()))
