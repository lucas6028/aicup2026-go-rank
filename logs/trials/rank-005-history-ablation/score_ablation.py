"""Score the rank-005 ablation variants on local val (seconds, CPU only).

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-005-history-ablation\\score_ablation.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))

import numpy as np

from rank_aggregate import GAIN, K, aggregate    # noqa: E402

VARIANTS = ['zero_250', 'zero_100', 'zero_25', 'zero_1', 'repeat_1']
ALWAYS_A = 0.1 + 0.2 * np.exp(-1)    # constant answer "A" on balanced val: exact 10%, a neighbour 20%


def main():
    a = np.load(os.path.join(HERE, 'ablation_logits_val.npz'))
    ref = np.load(os.path.join(PROJ, 'logs', 'trials', 'rank-003-aggregation-rules', 'rank_logits_val.npz'))
    same_q = all((a[k] == ref[k]).all() for k in ('qids', 'labels', 'gq'))
    diff = float(np.nanmax(np.abs(a['zero_250'] - ref['logits'])))
    print('sanity: same questions as rank-003: %s | zero_250 vs rank-003 logits max abs diff %.2g' % (same_q, diff))

    y, gq = a['labels'], a['gq']
    nq = len(y)
    y_game = y[gq]
    base = None
    print('\n%-9s %9s %9s %10s %22s %9s' % ('variant', 'game acc', 'q exact', 'q score', 'vs zero_250 (+-1 SE)', 'retained'))
    for name in VARIANTS:
        lg = a[name]
        game_acc = float((lg.argmax(1) == y_game).mean())
        _, prod_p, _ = aggregate(lg, gq, nq)
        pred = prod_p.argmax(1)                      # logprob-argmax, the S002 rule
        s = GAIN[pred, y]
        if base is None:
            base = s
        d = s - base
        kept = (s.mean() - ALWAYS_A) / (base.mean() - ALWAYS_A)
        print('%-9s %8.1f%% %8.1f%% %10.4f %+13.4f +- %.4f %8.0f%%'
              % (name, 100 * game_acc, 100 * (pred == y).mean(), s.mean(), d.mean(),
                 d.std(ddof=1) / np.sqrt(nq), 100 * kept))
        print('%-9s per-game answer counts %s' % ('', np.bincount(lg.argmax(1), minlength=K).tolist()))
    print('\nreference: always answering "A" scores %.4f on balanced val (0%% retained)' % ALWAYS_A)


if __name__ == '__main__':
    main()
