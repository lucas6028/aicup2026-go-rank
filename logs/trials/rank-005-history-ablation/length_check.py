"""rank-005 follow-up: how much do game length and the model's answer go together?

Same val questions as rank-003/005 (load_val, 200 per level, seed 0). CPU only, ~1-2 min
(mostly reading the training CSVs).

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-005-history-ablation\\length_check.py
"""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))

import numpy as np
import pandas as pd

from rank_logits import load_val, LEVELS     # noqa: E402

MOVE = re.compile(r';[BW]\[')


def main():
    qids, labels, sgfs, gq = load_val(per_level=200, seed=0)
    a = np.load(os.path.join(HERE, 'ablation_logits_val.npz'))
    assert (a['qids'] == qids).all() and (a['gq'] == gq).all()
    moves = np.array([len(MOVE.findall(s)) for s in sgfs])
    y = labels[gq]
    pred = a['zero_250'].argmax(1)

    d = pd.DataFrame({'moves': moves, 'true': y, 'pred': pred})
    print('Spearman(moves, true level) = %.3f' % d['moves'].corr(d['true'], method='spearman'))
    print('Spearman(moves, model answer) = %.3f' % d['moves'].corr(d['pred'], method='spearman'))

    print('\nmedian moves per TRUE level:')
    print('  ' + '  '.join('%s %d' % (LEVELS[k], d.loc[d.true == k, 'moves'].median()) for k in range(10)))
    print('median moves per MODEL answer:')
    print('  ' + '  '.join('%s %d' % (LEVELS[k], d.loc[d.pred == k, 'moves'].median())
                           if (d.pred == k).any() else '%s -' % LEVELS[k] for k in range(10)))

    d['bin'] = pd.cut(d['moves'], [0, 100, 150, 200, 250, 300, 1000])
    t = d.groupby('bin', observed=True).agg(
        games=('moves', 'size'),
        acc=('pred', lambda s: float((s == d.loc[s.index, 'true']).mean())),
        ans_D=('pred', lambda s: float((s == 0).mean())),
        ans_6D=('pred', lambda s: float((s == 9).mean())))
    print('\nby game length: share of games, model accuracy, share answered D / 6D')
    print(t.to_string(float_format=lambda v: '%.2f' % v))


if __name__ == '__main__':
    main()
