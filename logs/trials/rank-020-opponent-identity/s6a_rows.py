"""Row lists for a partial embedding pass (early look at an unfinished checkpoint; label-free).

  rows_opp_sim.npy  opponent sides needed in mode sim: every gallery game + calib pool + dev core pool
  rows_own_sim.npy  own sides needed for question prototypes: gsim pools, calib pool, dev core pool
Holdout games are in neither list.
"""
import sys, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

OUT = os.path.join(oppid.DATA, 'oppid'); os.makedirs(OUT, exist_ok=True)
g, _ = oppid.load_train()
part = g['player_id'].map(oppid.split_players()).to_numpy()
_, gs = oppid.gsim_draws(g, part, R=20)
calib = pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64)
dev = np.unique(ek.make_draws('dev', R=200)['gids'])
assert (part[calib] == 'calib').all() and (part[dev] == 'dev').all()
opp = np.unique(np.concatenate([np.where(part == 'gallery')[0], calib, dev]))
val = np.load(os.path.join(oppid.DATA, 'sid', 'run1', 'val_gids.npy')) if len(sys.argv) < 2 else np.load(sys.argv[1])
assert (part[val] == 'gallery').all()
own = np.unique(np.concatenate([gs['gids'], calib, dev, val]))     # + the encoder's held-out games (identity queries, s10)
assert not (part[opp] == 'holdout').any() and not (part[own] == 'holdout').any()
np.save(os.path.join(OUT, 'rows_opp_sim.npy'), opp)
np.save(os.path.join(OUT, 'rows_own_sim.npy'), own)
print('opp rows', len(opp), 'own rows', len(own))
