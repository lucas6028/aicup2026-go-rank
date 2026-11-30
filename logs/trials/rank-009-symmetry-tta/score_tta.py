"""rank-009: paired comparison of symmetry variants on the 2,000 local val questions.

Primary comparison (chosen before the run): mean8 vs sym0 under logprob-argmax and
logprob-balanced. Also per-game accuracy, and on test how many answers change.

Usage (from Task2_Project/; needs scipy for logprob-balanced):
    ..\\Task1_Project\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-009-symmetry-tta\\score_tta.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))

import numpy as np

from rank_aggregate import GAIN, K, aggregate, rules      # noqa: E402

VARIANTS = ['sym0', 'mean8', 'mean8prob']


def main():
    v = {n: np.load(os.path.join(HERE, n, 'rank_logits_val.npz')) for n in VARIANTS}
    y = v['sym0']['labels']
    nq = len(y)
    games_y = y[v['sym0']['gq']]
    res = {}
    for n in VARIANTS:
        lg = v[n]['logits']
        ok = ~np.isnan(lg[:, 0])
        acc = (lg[ok].argmax(1) == games_y[ok]).mean()
        _, prod_p, _ = aggregate(lg, v[n]['gq'], nq)
        r = rules(prod_p, prod_p, np.zeros(nq, int))
        res[n] = {k: GAIN[r[k], y] for k in ('logprob-argmax', 'logprob-balanced')}
        print('%-10s per-game acc %.4f  ' % (n, acc) + '  '.join(
            '%s %.4f' % (k, s.mean()) for k, s in res[n].items()))
    print('\npaired vs sym0 (mean +- 1 SE over %d questions):' % nq)
    for n in VARIANTS[1:]:
        for k in ('logprob-argmax', 'logprob-balanced'):
            d = res[n][k] - res['sym0'][k]
            print('  %-10s %-17s %+.4f +- %.4f' % (n, k, d.mean(), d.std(ddof=1) / np.sqrt(nq)))

    raw = np.load(os.path.join(HERE, 'tta_logits_val.npz'))['logits']
    ok = ~np.isnan(raw[:, 0, 0])
    per_sym = (raw[ok].argmax(-1) == games_y[ok, None]).mean(0)
    agree = (raw[ok].argmax(-1) == raw[ok, :1].argmax(-1)).mean(0)
    print('\nper-symmetry per-game acc: ' + ' '.join('%.4f' % a for a in per_sym))
    print('agreement of each symmetry\'s argmax with the identity: ' + ' '.join('%.3f' % a for a in agree))

    t = {n: np.load(os.path.join(HERE, n, 'rank_logits_test.npz')) for n in VARIANTS}
    groups = np.array([q.split('_')[0] for q in t['sym0']['qids']])
    pred = {}
    for n in VARIANTS:
        _, prod_p, _ = aggregate(t[n]['logits'], t[n]['gq'], len(groups))
        pred[n] = rules(prod_p, prod_p, groups)
    print('\ntest answers changed vs sym0:')
    for n in VARIANTS[1:]:
        print('  %-10s ' % n + '  '.join('%s %d' % (k, int((pred[n][k] != pred['sym0'][k]).sum()))
                                        for k in ('logprob-argmax', 'logprob-balanced')))
        print('  %-10s balanced dist %s' % (n, np.bincount(pred[n]['logprob-balanced'], minlength=K).tolist()))


if __name__ == '__main__':
    main()
