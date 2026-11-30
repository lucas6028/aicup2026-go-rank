"""Merge the Kaggle shard files humansl_<split>_s{0,1}of2.npz into data/humansl/humansl_<split>.npz and check them.

Run from Task2_Project/:  python -X utf8 kaggle/humansl/merge_shards.py <download_dir> <split> [<split> ...]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T2 = Path(__file__).resolve().parent.parent.parent
src = Path(sys.argv[1])
for split in sys.argv[2:]:
    opp = split.endswith('_opp')
    split = split[:-4] if opp else split
    tag = split + ('_opp' if opp else '')
    parts = [np.load(src / ('humansl_%s_s%dof2.npz' % (tag, i))) for i in range(2)]
    gid = np.concatenate([p['gid'] for p in parts])
    order = np.argsort(gid, kind='stable')
    out = {k: np.concatenate([p[k] for p in parts])[order] for k in ('feat', 'hd', 'logp_move', 'top1', 'turns')}
    out['gid'] = gid[order]
    out['feat_names'] = parts[0]['feat_names']
    out['profiles'] = parts[0]['profiles']
    assert len(np.unique(out['gid'])) == len(out['gid'])
    feat = out['feat']
    assert np.isfinite(feat).all(), 'non-finite features'
    if split == 'test':
        need = pd.read_csv(T2 / 'data/test_games.csv')['gid'].to_numpy()
    elif split == 'calib':
        need = pd.read_csv(T2 / 'data/humansl/calib_pool.csv')['gid'].to_numpy()
    else:
        pools = pd.read_csv(T2 / 'data/pools_v2.csv')
        pools = pools[pools['split'] == split]
        need = np.array([int(x) for c in pools['core'].dropna().astype(str) for x in c.split(';') if x])
    assert set(need) <= set(out['gid'].tolist()), 'missing gids: %d' % len(set(need) - set(out['gid'].tolist()))
    np.savez(T2 / 'data/humansl' / ('humansl_%s.npz' % tag), **out)
    names = [str(x) for x in out['feat_names']]
    print('%s: %d games (needed %d), F=%d, mean top1 per profile %s, mean logP %s, n_scored mean %.1f, hd counts %s'
          % (tag, len(out['gid']), len(need), feat.shape[1],
             np.round(feat[:, 6:12].mean(0), 3).tolist(), np.round(feat[:, :6].mean(0), 3).tolist(),
             feat[:, 12].mean(), dict(zip(*np.unique(out['hd'], return_counts=True)))))
    print('  feat_names', names)
