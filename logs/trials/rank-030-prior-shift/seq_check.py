"""rank-030: does the move-sequence encoder add to the CNN members + opening NB? Identity only (no rank label).

    python -X utf8 logs/trials/rank-030-prior-shift/seq_check.py data/sid/seq_val_a [data/sid/seq_val_b]

Queries: the 28,045 held-out own sides of the validation-gallery encoders. Candidates: the CNN ensemble's 50 best
(data/oppid/val/enc_lab_val_e2dp.npz). Weights of the NB and sequence scores are chosen on one half of the PLAYERS
(mean log-probability of the true player), top-1 is reported on the other half."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import oppid  # noqa: E402

g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
lab = np.load(os.path.join(ROOT, 'data', 'oppid', 'val', 'enc_lab_val_e2dp.npz'))
rows, idx, cnn = lab['rows'], lab['idx'], lab['val'].astype(np.float64)
truth = pid[rows]
hit = idx == truth[:, None]
pos, cover = hit.argmax(1), hit.any(1)
nb = np.load(os.path.join(ROOT, 'data', 'oppid', 'nb_val.npz'))
names = [l.strip() for l in open(os.path.join(ROOT, 'data', 'sid', 'sid_val_d20', 'classes.txt')) if l.strip()]
cls_of_pid = np.full(len(players), -1)
cls_of_pid[pd.Index(players).get_indexer(names)] = np.arange(len(names))
o = pd.Index(nb['rows']).get_indexer(rows)
assert (o >= 0).all()
cidx = cls_of_pid[idx]
assert (cidx >= 0).all()
nbs = np.take_along_axis(nb['score'][o].astype(np.float64), cidx, 1)
nbs = nbs - nbs.max(1, keepdims=True)
seqs = []
for run in sys.argv[1:]:
    e = np.load(os.path.join(run, 'emb_val.npy')).astype(np.float32)
    W = np.load(os.path.join(run, 'W.npy')).astype(np.float32)
    vg = np.load(os.path.join(run, 'val_gids.npy'))
    cl = [l.strip() for l in open(os.path.join(run, 'classes.txt')) if l.strip()]
    assert cl == names, 'classes differ'
    oo = pd.Index(vg).get_indexer(rows)
    assert (oo >= 0).all()
    full = 24.0 * e[oo] @ W.T                                    # [V, classes]
    print('%s alone, all %d classes: top-1 %.4f' % (os.path.basename(run), len(names), (full.argmax(1) == cls_of_pid[truth]).mean()))
    seqs.append(np.take_along_axis(full, cidx, 1).astype(np.float64))
rng = np.random.default_rng(0)
half = rng.integers(0, 2, len(players))[truth] == 0              # fit half / report half, by player


def stats(s, m):
    top1 = ((s.argmax(1) == pos) & cover)[m].mean()
    best = -np.inf
    for T in (0.5, 0.75, 1.0, 1.5, 2.0):
        z = T * s
        z = z - z.max(1, keepdims=True)
        lp = z[np.arange(len(z)), pos] - np.log(np.exp(z).sum(1))
        best = max(best, lp[m & cover].mean())
    return top1, best


def best_w(base, extra, m, grid):
    return max((stats(base + w * extra, m)[1], w) for w in grid)[1]


print('held-out queries %d | true player among the 50 candidates %.4f | report half: %d queries' % (len(rows), cover.mean(), (~half).sum()))
print('CNN (d20 + w192) alone:            top-1 %.4f' % stats(cnn, ~half)[0])
beta = best_w(cnn, nbs, half, (0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.09))
base = cnn + beta * nbs
print('CNN + NB (beta %.3f):              top-1 %.4f' % (beta, stats(base, ~half)[0]))
GRID = (0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0)
for k, s in enumerate(seqs):
    gcn = best_w(cnn, s, half, GRID)
    gam = best_w(base, s, half, GRID)
    print('run %d: CNN + seq (gamma %.2f): top-1 %.4f | CNN + NB + seq (gamma %.2f): top-1 %.4f (%+.4f over CNN + NB)' % (
        k, gcn, stats(cnn + gcn * s, ~half)[0], gam, stats(base + gam * s, ~half)[0], stats(base + gam * s, ~half)[0] - stats(base, ~half)[0]))
if len(seqs) > 1:
    s = sum(seqs) / len(seqs)
    gam = best_w(base, s, half, GRID)
    print('both runs averaged: CNN + NB + seq (gamma %.2f): top-1 %.4f (%+.4f over CNN + NB)' % (gam, stats(base + gam * s, ~half)[0], stats(base + gam * s, ~half)[0] - stats(base, ~half)[0]))
