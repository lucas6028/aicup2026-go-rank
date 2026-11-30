"""rank-026 diag6: a LABELLED analogue of the test pattern without the stack. In the training files, for each owner,
take the opponent sides recognised confidently as another labelled player (all-players gallery, S018's encoders,
the same recognition probabilities as the personal profiles, top p >= 0.8). Per owner: mean (opponent label - own label)
over those games. Question: for owners who win more (whole-file last-move share), are their confidently known
opponents below their own label, and is that stronger for small-file owners (the off-equilibrium population)?

  - If labels follow the matchmaking (the opponents), the slope on win share stays near the large-file baseline:
    opponents' labels track the owner's label whatever his record. That is what direction A assumes.
  - If small-file winners carry labels above their opponents (slope clearly more negative than the baseline), their
    labels are ahead of whom they were matched with, so A would under-read them.

    python -X utf8 diag6.py    (run from Task2_Project; CPU; training labels only; no stack, no dev/holdout/test labels)
"""
import os
import sys

os.environ.setdefault('IDPIPE_TAG', '_e2dp')
os.environ.setdefault('IDPIPE_FIT', 'e2dp')
os.environ.setdefault('IDPIPE_RUNS', 'all:sid_all_d20,sid_all_w192')
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import idpipe as ip  # noqa: E402

rng = np.random.default_rng(0)
X = ip.Ctx('all')
P, PB = ip._load_params()
labB = X.load('ens_lab_poolB.npz')
idx, val = labB['idx'][:, :ip.TOPM], labB['val'][:, :ip.TOPM]
p, _ = ip.lab_probs(idx, val, PB['a'], PB['c0'])
g = X.g
assert (g.index.to_numpy() == np.arange(len(g))).all()
last = ((g['n_moves'].to_numpy() % 2 == 1) == X.is_b).astype(float)
ok = X.hd <= 1
fsize = np.bincount(X.pid[ok], minlength=len(X.players))
fwin = np.bincount(X.pid[ok], weights=last[ok], minlength=len(X.players)) / np.maximum(fsize, 1)

for thr in (0.8, 0.9):
    k = p[:, 0] >= thr
    rows, who = labB['rows'][k], idx[k, 0]
    owner = X.pid[rows]
    even = X.hd[rows] == 0
    assert (owner != who).all()
    diff = (X.plevel[who] - X.plevel[owner]).astype(float)
    print('top p >= %.1f: %d confident opponent sides (%d in even games)' % (thr, k.sum(), even.sum()))
    # per-game check (rank-024 section 7): owner made the last move, by level difference, even games
    lg = last[rows]
    print('  per game, even games: owner made the last move at opponent - owner = -2/-1/0/+1/+2: %s' % ' / '.join(
        '%.3f' % lg[even & (diff == dd)].mean() for dd in (-2, -1, 0, 1, 2)))
    for gname, m_e in (('even games', even), ('all HD<=1', X.hd[rows] <= 1)):
        o, dfx = owner[m_e], diff[m_e]
        s = np.bincount(o, weights=dfx, minlength=len(X.players))
        c = np.bincount(o, minlength=len(X.players)).astype(float)
        has = c >= 1
        print('  %s: owners with >= 1 confident opponent %d' % (gname, has.sum()))
        print('    file size    owners  edges | mean (opp - own) | slope on (win share - 0.5), owner-weighted by edges, owner bootstrap | win share mean, sd')
        for lo, hi in ((1, 20), (20, 40), (40, 80), (80, 160), (160, 10 ** 6)):
            m = has & (fsize >= lo) & (fsize < hi)
            ids = np.where(m)[0]
            if len(ids) < 30:
                continue
            y, w, x = s[ids] / c[ids], c[ids], fwin[ids] - 0.5

            def fit(ii):
                W = w[ii]
                A = np.column_stack([np.ones(len(ii)), x[ii]]) * np.sqrt(W)[:, None]
                return np.linalg.lstsq(A, y[ii] * np.sqrt(W), rcond=None)[0]
            b = fit(np.arange(len(ids)))
            bs = np.array([fit(rng.integers(0, len(ids), len(ids))) for _ in range(400)])
            print('    [%4d,%7d) %6d %6d | %+.3f +- %.3f | %+.2f +- %.2f levels per unit share | %.3f, %.3f' % (
                lo, hi, len(ids), int(w.sum()), np.average(y, weights=w), bs[:, 0].std(), b[1], bs[:, 1].std(), fwin[ids].mean(), fwin[ids].std()))
