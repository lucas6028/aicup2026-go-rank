"""rank-024 a1: does averaging encoders recognise more players? Identity only (the encoders' common held-out games).

    a1_ens_val.py run1 sid_val_s7 sid_val_s7_crop      (folders under data/sid/)

All runs must share classes.txt and val_gids.npy (same --split-seed). Score of a run = scale * cosine(embedding of
the held-out game's own side, classifier row). Reports top-1 / log-probability of the true player for each run and
for averages of the scores, alone and with the NB opening score added (beta re-chosen per variant on half of the
players, reported on the other half).
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid  # noqa: E402

runs = sys.argv[1:]
SID = os.path.join(oppid.DATA, 'sid')
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(SID, runs[0], 'classes.txt')) if l.strip()]
val_all = np.sort(np.load(os.path.join(SID, runs[0], 'val_gids.npy')))
val = np.sort(np.random.default_rng(1).choice(val_all, 10000, replace=False))      # 10,000 of the 28,045 held-out games (RAM)
cls_of_pid = np.full(len(players), -1)
cls_of_pid[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
y = cls_of_pid[pid[val]]
assert (y >= 0).all()
S = {}
for r in runs:
    assert [l.strip() for l in open(os.path.join(SID, r, 'classes.txt')) if l.strip()] == classes, r
    assert (np.sort(np.load(os.path.join(SID, r, 'val_gids.npy'))) == val_all).all(), 'held-out games differ: ' + r
    ck = torch.load(os.path.join(SID, r, 'best.pth'), map_location='cpu', weights_only=False)
    W = torch.nn.functional.normalize(ck['model']['W'].float(), dim=1).numpy()
    e = np.asarray(np.load(os.path.join(SID, r, 'emb_train_own.npy'), mmap_mode='r')[val], np.float32)
    assert (np.abs(e).sum(1) > 0).all(), 'missing own-side embeddings in ' + r
    S[r] = (ck['cfg']['scale'] * e @ W.T).astype(np.float32)
    print('%-18s epoch %s' % (r, ck.get('epoch')), flush=True)
nb = np.load(os.path.join(oppid.DATA, 'oppid', 'nb_val.npz'))
o = np.argsort(nb['rows'])
assert (nb['rows'][o] == val_all).all()
NB = nb['score'][o[np.searchsorted(val_all, val)]].astype(np.float32)
half = (np.random.default_rng(0).random(len(players)) < 0.5)[pid[val]]
ar = np.arange(len(val))


def lsm(s):
    m = s.max(1, keepdims=True)
    return s - (m + np.log(np.exp(s - m).sum(1, keepdims=True)))


def rep(name, s):
    lp = lsm(s)
    line = '%-44s top-1 %.4f  logp %.4f' % (name, (s.argmax(1) == y).mean(), lp[ar, y].mean())
    best = None
    for b in (0.02, 0.03, 0.045, 0.06, 0.08, 0.11):
        t = s + b * NB
        lpt = lsm(t)
        v = lpt[ar, y][half].mean()
        if best is None or v > best[0]:
            best = (v, b, (t.argmax(1) == y)[~half].mean(), lpt[ar, y][~half].mean())
    print(line + ' | + NB (beta %.3f from the fit half): other half top-1 %.4f logp %.4f (encoder alone there: %.4f)' % (
        best[1], best[2], best[3], (s.argmax(1) == y)[~half].mean()), flush=True)


for r in runs:
    rep(r, S[r])
import itertools
for k in range(2, len(runs) + 1):
    for c in itertools.combinations(runs, k):
        rep('mean(' + ', '.join(x.replace('sid_val_', '') for x in c) + ')', sum(S[x] for x in c) / k)
# agreement between members
for a, b in itertools.combinations(runs, 2):
    print('top-1 agreement %s vs %s: %.3f; both right %.3f, exactly one right %.3f' % (
        a, b, (S[a].argmax(1) == S[b].argmax(1)).mean(), ((S[a].argmax(1) == y) & (S[b].argmax(1) == y)).mean(), ((S[a].argmax(1) == y) ^ (S[b].argmax(1) == y)).mean()))
