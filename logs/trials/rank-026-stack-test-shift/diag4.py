"""rank-026 diag4: are small-file players off-equilibrium in TRAINING too, and does any labelled set with honest stack
predictions (dev, calib) contain them?   python -X utf8 diag4.py   (run from Task2_Project; CPU; no labels scored)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import evalkit as ek  # noqa: E402

tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'player_id', 'color', 'n_moves', 'level'], dtype={'player_id': str})
tr['hd'] = ek.hd_table().reindex(tr['gid']).to_numpy()
tr = tr[tr['hd'] <= 1]
tr['last'] = ((tr['n_moves'] % 2 == 1) == (tr['color'] == 'B')).astype(float)
p = tr.groupby('player_id').agg(m=('last', 'mean'), k=('last', 'size'), level=('level', 'first'))
sp = pd.read_csv('data/players_v2.csv', dtype={'player_id': str}).set_index('player_id')['split']
p['split'] = sp.reindex(p.index).to_numpy()
print('training players by HD<=1 file size: whole-file last-move share mean, sd of true rates (after chance), players by split')
for lo, hi in ((1, 20), (20, 40), (40, 80), (80, 160), (160, 10 ** 6)):
    q = p[(p.k >= lo) & (p.k < hi)]
    exc = q.m.var() - (q.m * (1 - q.m) / q.k).mean()
    print('  [%4d,%7d) mean %.3f  sd of true rates %.3f  players %d  %s' % (lo, hi, q.m.mean(), np.sqrt(max(exc, 0)), len(q), q.split.value_counts().to_dict()))
print('mean share by level (all sizes):', p.groupby('level').m.mean().round(3).to_dict())

c = pd.read_csv('logs/trials/rank-015-permove/calib_players.csv', dtype=str)
kk = p['k'].reindex(c['player_id']).fillna(0)
print('\ncalib players (%d): HD<=1 file size quantiles 0/10/25/50/75/90%% %s | under 20 games: %d | under 40: %d' % (
    len(c), np.quantile(kk, [0, .1, .25, .5, .75, .9]).round(0).tolist(), (kk < 20).sum(), (kk < 40).sum()))
dv = ek.make_draws('dev', R=200)
kd = p['k'].reindex(np.unique(dv['pid'][:8])).fillna(0)
print('dev players in draws 0-7 (%d): HD<=1 file size quantiles %s | under 20: %d | under 40: %d' % (
    len(kd), np.quantile(kd, [0, .1, .25, .5, .75, .9]).round(0).tolist(), (kd < 20).sum(), (kd < 40).sum()))
