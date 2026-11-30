"""Build the calib pool (<=30 same-colour HD<=1 games per calib player, seed 0) and its Kaggle staging folder.

Run from Task2_Project/:  python -X utf8 kaggle/humansl/build_calib.py
Writes data/humansl/calib_pool.csv (player_id, level, colour, gid) and data/humansl/calib_stage/ (moves, games, hd).
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

T2 = Path(__file__).resolve().parent.parent.parent
calib = pd.read_csv(T2 / 'logs/trials/rank-015-permove/calib_players.csv')
games = pd.read_csv(T2 / 'data/train_games.csv', usecols=['gid', 'player_id', 'color', 'n_moves', 'start', 'level'])
hd = pd.read_csv(T2 / 'data/train_hd.csv').set_index('gid')['hd']
players = pd.read_csv(T2 / 'data/players_v2.csv').set_index('player_id')
assert (players.loc[calib['player_id'], 'split'] == 'train_v2').all()
games['hd'] = games['gid'].map(hd)
col = dict(zip(calib['player_id'], calib['colour']))
g = games[games['player_id'].isin(col)]
g = g[(g['color'] == g['player_id'].map(col)) & (g['hd'] <= 1)]
rows = []
for pid, grp in g.groupby('player_id'):
    gids = np.sort(grp['gid'].to_numpy())
    rng = np.random.default_rng([0, 77, int(hashlib.sha256(pid.encode()).hexdigest()[:8], 16)])
    if len(gids) > 30:
        gids = np.sort(rng.choice(gids, 30, replace=False))
    rows += [(pid, grp['level'].iloc[0], col[pid], int(x)) for x in gids]
pool = pd.DataFrame(rows, columns=['player_id', 'level', 'colour', 'gid'])
out = T2 / 'data/humansl'
out.mkdir(exist_ok=True)
pool.to_csv(out / 'calib_pool.csv', index=False)
print('players', pool['player_id'].nunique(), 'of', len(calib), '| games', len(pool),
      '| per player min/median/max', pool.groupby('player_id').size().agg(['min', 'median', 'max']).tolist())

sel = games.set_index('gid').loc[pool['gid']].reset_index()
mv = np.load(T2 / 'data/train_moves.npy', mmap_mode='r')
parts = [np.asarray(mv[int(s):int(s) + int(n)]) for s, n in zip(sel['start'], sel['n_moves'])]
sel['start'] = np.concatenate([[0], np.cumsum(sel['n_moves'].to_numpy())[:-1]])
st = out / 'calib_stage'
st.mkdir(exist_ok=True)
np.save(st / 'train_moves.npy', np.concatenate(parts).astype(np.int16))
np.save(st / 'train_cap.npy', np.zeros(1, np.int16))
sel[['gid', 'color', 'n_moves', 'start']].to_csv(st / 'train_games.csv', index=False)
hd.loc[pool['gid']].reset_index().to_csv(st / 'train_hd.csv', index=False)
pool[['gid']].to_csv(st / 'calib_pool.csv', index=False)
print('sha256 calib_pool.csv', hashlib.sha256((out / 'calib_pool.csv').read_bytes()).hexdigest())
