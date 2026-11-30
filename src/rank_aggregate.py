"""Turn per-game rank logits into one answer per question, score rules on local val,
and optionally write a test submission.

Metric: 1 for the exact level, 1/e for +-1 level, else 0.

Usage (from Task2_Project/):
    .venv\\Scripts\\python.exe -X utf8 src\\rank_aggregate.py logs\\trials\\rank-003-aggregation-rules
    .venv\\Scripts\\python.exe -X utf8 src\\rank_aggregate.py <trial dir> --rule logprob-argmax --write <csv>

logprob-balanced (rank-004) needs scipy and assumes every level has the same number of questions.
"""
import argparse
import os

import numpy as np
import pandas as pd

LEVELS = np.array(['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D'])
K = len(LEVELS)
# GAIN[pred, true]
GAIN = np.array([[1.0 if p == t else (np.exp(-1) if abs(p - t) == 1 else 0.0)
                  for t in range(K)] for p in range(K)])


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def aggregate(logits, gq, nq):
    """Per question: mean of game probabilities, and normalised mean of game log-probabilities."""
    ok = ~np.isnan(logits[:, 0])
    p = softmax(logits[ok])
    lp = np.log(p + 1e-12)
    g = gq[ok]
    cnt = np.bincount(g, minlength=nq)[:, None]
    mean_p = np.zeros((nq, K)); np.add.at(mean_p, g, p)
    mean_lp = np.zeros((nq, K)); np.add.at(mean_lp, g, lp)
    mean_p /= np.maximum(cnt, 1)
    mean_lp /= np.maximum(cnt, 1)
    return mean_p, softmax(mean_lp), cnt[:, 0]


def balanced(prob, groups):
    """Answer every level equally often within each group (ceil(n/K) per level), maximising the summed
    expected score. Only right if the true levels are balanced too; see trial rank-004."""
    from scipy.optimize import linear_sum_assignment   # only this rule needs scipy
    exp_score = prob @ GAIN.T
    pred = np.empty(len(prob), int)
    for g in np.unique(groups):
        rows = np.flatnonzero(groups == g)
        cols = np.repeat(np.arange(K), -(-len(rows) // K))
        r, c = linear_sum_assignment(-exp_score[rows][:, cols])
        pred[rows[r]] = cols[c]
    return pred


RULES = ['meanprob-argmax', 'meanprob-expscore', 'logprob-argmax', 'logprob-expscore', 'logprob-balanced']


def rules(mean_p, prod_p, groups):
    """groups: one label per question; logprob-balanced balances the answers within each label."""
    return {
        'meanprob-argmax': mean_p.argmax(1),            # the tutorial's rule
        'meanprob-expscore': (mean_p @ GAIN.T).argmax(1),
        'logprob-argmax': prod_p.argmax(1),
        'logprob-expscore': (prod_p @ GAIN.T).argmax(1),
        'logprob-balanced': balanced(prod_p, groups),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('trial_dir', help='folder holding rank_logits_val.npz / rank_logits_test.npz')
    ap.add_argument('--rule', choices=RULES)
    ap.add_argument('--write', help='submission CSV to write with --rule')
    ap.add_argument('--compare', help='earlier submission CSV to count changed answers against')
    args = ap.parse_args()

    val_path = os.path.join(args.trial_dir, 'rank_logits_val.npz')
    if os.path.exists(val_path):
        v = np.load(val_path)
        y = v['labels']
        nq = len(y)
        mean_p, prod_p, cnt = aggregate(v['logits'], v['gq'], nq)
        print('local val: %d questions, %.1f games/question (test averages 12.5)' % (nq, cnt.mean()))
        res = rules(mean_p, prod_p, np.zeros(nq, int))
        base = GAIN[res['meanprob-argmax'], y]
        for name, pred in res.items():
            s = GAIN[pred, y]
            d = s - base
            print('  %-18s score %.4f  exact %.3f  vs meanprob-argmax %+.4f +- %.4f (1 SE)  dist %s'
                  % (name, s.mean(), (pred == y).mean(), d.mean(), d.std(ddof=1) / np.sqrt(nq),
                     np.bincount(pred, minlength=K).tolist()))
        for lo, hi in ((5, 9), (10, 14), (15, 20)):
            m = (cnt >= lo) & (cnt <= hi)
            print('  games %2d-%2d (n=%4d): %s' % (lo, hi, m.sum(), '  '.join(
                '%s %.3f' % (name, GAIN[pred[m], y[m]].mean()) for name, pred in res.items())))

    test_path = os.path.join(args.trial_dir, 'rank_logits_test.npz')
    if not os.path.exists(test_path):
        return
    t = np.load(test_path)
    nq = len(t['qids'])
    mean_p, prod_p, _ = aggregate(t['logits'], t['gq'], nq)
    res = rules(mean_p, prod_p, np.array([q.split('_')[0] for q in t['qids']]))   # balance pub / priv apart
    old = pd.read_csv(args.compare) if args.compare else None
    print('test: %d questions' % nq)
    for name, pred in res.items():
        msg = '  %-18s dist %s' % (name, np.bincount(pred, minlength=K).tolist())
        if old is not None:
            assert (old['question_id'].values == t['qids']).all()
            msg += '  changes vs %s: %d' % (os.path.basename(args.compare),
                                            int((LEVELS[pred] != old['pred_rank'].values).sum()))
        print(msg)

    if args.write:
        if not args.rule:
            raise SystemExit('--write needs --rule')
        sub = pd.DataFrame({'question_id': t['qids'], 'pred_rank': LEVELS[res[args.rule]]})
        sub.to_csv(args.write, index=False)
        print('wrote %s (%d rows) using %s' % (args.write, len(sub), args.rule))


if __name__ == '__main__':
    main()
