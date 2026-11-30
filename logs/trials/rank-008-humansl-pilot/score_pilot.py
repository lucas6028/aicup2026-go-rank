"""rank-008: turn humanSL move log-likelihoods into levels and score them on held-out players.

Per question, the feature curve is the mean log P(played move | profile) over all scored moves,
one value per humanSL profile (only moves scored under every profile are used). A multinomial
logistic regression maps the curve to the 10 levels. Every rank-007 question is a different
player, so plain K-fold cross-validation over questions is player-disjoint.

Optional --cnn: an npz with per-game CNN logits for the same games (cnn_on_heldout.py). The CNN
was trained on games of these same players (rank-001 split by game), so CNN numbers here are
optimistic and only a reference, not a fair comparison.

Usage (from Task2_Project/; needs scikit-learn, e.g. Task1_Project's venv):
    ..\\Task1_Project\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-008-humansl-pilot\\score_pilot.py <npz> [--cnn <npz>]
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))

import numpy as np

from rank_aggregate import GAIN, K, LEVELS, aggregate, balanced     # noqa: E402


def load_partial(path, per_level):
    """A humansl_logp.py .partial.npz plus question metadata rebuilt from the rank-007 CSV (same order as
    load_heldout), restricted to questions whose games are fully scored under every profile."""
    import pandas as pd
    p = dict(np.load(path))
    q = pd.read_csv(os.path.join(PROJ, 'logs', 'trials', 'rank-007-heldout-questions', 'heldout_questions.csv'))
    q = q[q['order'] < per_level].sort_values(['label', 'order'], kind='stable').reset_index(drop=True)
    gq = np.repeat(np.arange(len(q)), q['n_games'].to_numpy())
    assert len(gq) == len(p['turns'])
    has = p['turns'][:, 0] >= 0
    full = np.ones(len(q), bool)
    np.logical_and.at(full, gq, p['qdone'].all(1) | ~has)
    keep_g = full[gq]
    new_q = -np.ones(len(q), int)
    new_q[full] = np.arange(full.sum())
    d = {k: p[k][keep_g] for k in ('turns', 'logp', 'top1')}
    d.update(qids=q['question_id'].to_numpy()[full].astype(str), labels=q['label'].to_numpy()[full],
             gq=new_q[gq[keep_g]], profiles=p['profiles'], seconds=np.nan)
    print('partial file: %d of %d questions complete' % (full.sum(), len(q)))
    return d


def curves(d, per_game=None, seed=0):
    """per_game: keep a random subset of at most this many scored moves per game (None = all)."""
    lp = d['logp'].astype(np.float64)                  # (games, M, P)
    ok = np.isfinite(lp).all(-1)                        # moves scored under every profile
    if per_game is not None:
        rng = np.random.default_rng(seed)
        for g in range(len(ok)):
            idx = np.flatnonzero(ok[g])
            if len(idx) > per_game:
                ok[g, rng.choice(idx, len(idx) - per_game, replace=False)] = False
    nq = len(d['qids'])
    gq = d['gq']
    s = np.zeros((nq, lp.shape[-1]))
    c = np.zeros(nq)
    for g in range(lp.shape[0]):
        m = ok[g]
        s[gq[g]] += lp[g][m].sum(0)
        c[gq[g]] += m.sum()
    return s / np.maximum(c, 1)[:, None], c


def cv_probs(X, y, folds=5, seed=0, C=1.0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    P = np.zeros((len(y), K))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(X[tr], y[tr])
        P[np.ix_(te, clf.classes_)] = clf.predict_proba(X[te])
    return P


def cv_ordinal(X, y, folds=5, seed=0, alpha=1.0):
    """Secondary (added after the interim look): one scalar strength score by ridge regression of the
    level index on the features, then P(level) from a Gaussian around the prediction with the training
    residual SD. Far fewer parameters than the 10-class LR."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    P = np.zeros((len(y), K))
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y):
        reg = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(X[tr], y[tr])
        sd = np.std(y[tr] - reg.predict(X[tr]))
        z = (np.arange(K)[None, :] - reg.predict(X[te])[:, None]) / sd
        P[te] = np.exp(-0.5 * z ** 2)
        P[te] /= P[te].sum(1, keepdims=True)
    return P


def report(name, P, y, ref=None):
    out = {}
    for rule, pred in (('argmax', P.argmax(1)), ('expscore', (P @ GAIN.T).argmax(1)),
                       ('balanced', balanced(P, np.zeros(len(y), int)))):
        s = GAIN[pred, y]
        msg = '  %-28s %-8s score %.4f +- %.4f  exact %.3f' % (name, rule, s.mean(), s.std(ddof=1) / np.sqrt(len(y)),
                                                              (pred == y).mean())
        if ref is not None:
            d = s - ref[rule]
            msg += '  vs ref %+.4f +- %.4f' % (d.mean(), d.std(ddof=1) / np.sqrt(len(y)))
        print(msg)
        out[rule] = s
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('npz')
    ap.add_argument('--cnn', help='npz with per-game CNN logits for the same games (qids, gq, logits)')
    ap.add_argument('--partial-per-level', type=int,
                    help='npz is a .partial.npz written with --per-level N; score its complete questions only')
    args = ap.parse_args()
    if args.partial_per_level:
        d = load_partial(args.npz, args.partial_per_level)
        args.cnn = None                                  # question subsets differ; skip the reference
    else:
        d = np.load(args.npz, allow_pickle=False)
    y = d['labels'].astype(int)
    prof = [str(p) for p in d['profiles']]
    S, cnt = curves(d)
    nq = len(y)
    print('%d questions (%s per level), %d profiles, %.0f scored moves per question, %.0f s of KataGo'
          % (nq, np.bincount(y, minlength=K).tolist(), len(prof), cnt.mean(), float(d['seconds'])))
    fin = np.isfinite(d['logp'])
    print('non-finite log-probs: %d of %d scored entries' % (int((~fin & (d['turns'][..., None] >= 0)).sum()),
                                                              int((d['turns'] >= 0).sum()) * len(prof)))
    print('top-1 match rate by profile: ' + '  '.join(
        '%s %.3f' % (p.replace('rank_', ''), (d['top1'][..., i] == 1).sum() / max((d['top1'][..., i] >= 0).sum(), 1))
        for i, p in enumerate(prof)))

    print('\nmean log-likelihood curve by true level (rows) and profile (columns):')
    print('        ' + ' '.join('%6s' % p.replace('rank_', '') for p in prof))
    for lv in range(K):
        m = y == lv
        if m.any():
            print('  %-4s  ' % LEVELS[lv] + ' '.join('%6.3f' % v for v in S[m].mean(0)))
    best = S.argmax(1)
    print('\nbest profile per question (rows = true level):')
    print('        ' + ' '.join('%5s' % p.replace('rank_', '') for p in prof))
    for lv in range(K):
        m = y == lv
        if m.any():
            print('  %-4s  ' % LEVELS[lv] + ' '.join('%5d' % v for v in np.bincount(best[m], minlength=len(prof))))

    Xc = S - S.mean(1, keepdims=True)                   # shape of the curve
    X = np.column_stack([Xc, S.mean(1)])                # plus its overall level
    print('\nquestion score, 5-fold CV over questions (= over players):')
    base = report('humanSL curve (LR)', cv_probs(X, y), y)
    report('humanSL curve shape only', cv_probs(Xc, y), y, base)
    report('ordinal ridge (secondary)', cv_ordinal(X, y), y, base)
    report('ordinal ridge, shape only', cv_ordinal(Xc, y), y, base)

    print('\nfewer scored moves per game (random subset), same LR:')
    for m in (5, 10):
        Sm, cm = curves(d, per_game=m)
        Xm = np.column_stack([Sm - Sm.mean(1, keepdims=True), Sm.mean(1)])
        report('humanSL, %d moves/game (%.0f/q)' % (m, cm.mean()), cv_probs(Xm, y), y, base)

    print('\nfewer profiles (cost knob), all scored moves:')
    for name, cols in (('every other profile (%d)' % len(prof[::2]), list(range(0, len(prof), 2))),
                       ('4 profiles 15k/5k/1d/5d', [prof.index(p) for p in ('rank_15k', 'rank_5k', 'rank_1d', 'rank_5d')
                                                    if p in prof])):
        Sp = S[:, cols]
        Xp = np.column_stack([Sp - Sp.mean(1, keepdims=True), Sp.mean(1)])
        report(name, cv_probs(Xp, y), y, base)

    if args.cnn:
        c = np.load(args.cnn, allow_pickle=False)
        assert (c['qids'] == d['qids']).all() and (c['gq'] == d['gq']).all()
        _, prod_p, _ = aggregate(c['logits'], c['gq'], nq)
        print('\nCNN reference -- NOT a fair comparison: ~90% of these exact games were in the CNN training split'
              ' (cnn_seen_share.txt), so CNN and humanSL+CNN numbers are inflated; never fit submission weights here:')
        cnn = report('CNN logprob (no CV)', prod_p, y, base)
        lp = np.log(prod_p + 1e-12)
        report('CNN logprob via LR (CV)', cv_probs(lp, y), y, base)
        report('humanSL + CNN (LR, CV)', cv_probs(np.column_stack([X, lp]), y), y, base)
        del cnn


if __name__ == '__main__':
    main()
