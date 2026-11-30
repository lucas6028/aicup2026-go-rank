"""Stage and push the engine (rank-018) Kaggle dataset / kernel (account haoping6028, `uvx --with six kaggle`).

Run from Task2_Project/:
    python -X utf8 kaggle/engine/push.py data [--version "msg"] --net PATH_TO_NET.bin.gz
    python -X utf8 kaggle/engine/push.py kernel
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T2 = HERE.parent.parent
KAGGLE = ['uvx', '--with', 'six', 'kaggle']
SLUG = 'aicup2026-go-engine-data'


def kaggle(args, cwd):
    print('$', ' '.join(KAGGLE + args), flush=True)
    subprocess.run(KAGGLE + args, cwd=cwd, check=True)


if sys.argv[1] == 'data':
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    st = tmp / SLUG
    st.mkdir()
    pools = pd.read_csv(T2 / 'data/pools_v2.csv')
    pools = pools[pools['split'].isin(['dev', 'holdout'])]
    calib = pd.read_csv(T2 / 'data/humansl/calib_pool.csv')
    gids = np.unique(np.concatenate([[int(x) for c in pools['core'].dropna().astype(str) for x in c.split(';') if x],
                                     calib['gid'].to_numpy()]))
    tgm = pd.read_csv(T2 / 'data/train_games.csv').set_index('gid').loc[gids].reset_index()
    mv = np.load(T2 / 'data/train_moves.npy', mmap_mode='r')
    parts = [np.asarray(mv[int(s0):int(s0) + int(n)]) for s0, n in zip(tgm['start'], tgm['n_moves'])]
    tgm['start'] = np.concatenate([[0], np.cumsum(tgm['n_moves'].to_numpy())[:-1]])
    np.save(st / 'train_moves.npy', np.concatenate(parts).astype(np.int16))
    np.save(st / 'train_cap.npy', np.zeros(1, np.int16))
    tgm[['gid', 'color', 'n_moves', 'start']].to_csv(st / 'train_games.csv', index=False)
    pd.read_csv(T2 / 'data/train_hd.csv').set_index('gid').loc[gids].reset_index().to_csv(st / 'train_hd.csv', index=False)
    pools.to_csv(st / 'pools_v2.csv', index=False)
    calib.to_csv(st / 'calib_pool.csv', index=False)
    pd.read_csv(T2 / 'data/test_games.csv')[['gid', 'color', 'hd', 'n_moves', 'start']].to_csv(st / 'test_games.csv', index=False)
    shutil.copy(T2 / 'data/test_moves.npy', st / 'test_moves.npy')
    np.save(st / 'test_cap.npy', np.zeros(1, np.int16))
    shutil.copy(T2 / 'src/engine_feats.py', st / 'engine_feats.py')
    shutil.copy(T2 / 'src/go_data.py', st / 'go_data.py')
    shutil.copy(sys.argv[sys.argv.index('--net') + 1], st / 'net.bin.gz')
    (st / 'dataset-metadata.json').write_text(json.dumps(
        {'title': SLUG, 'id': 'haoping6028/' + SLUG, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    print('staged', sum(p.stat().st_size for p in st.iterdir()) / 1e6, 'MB; train games', len(gids), flush=True)
    if '--version' in sys.argv:
        kaggle(['datasets', 'version', '-p', SLUG, '-m', sys.argv[sys.argv.index('--version') + 1]], cwd=tmp)
    else:
        kaggle(['datasets', 'create', '-p', SLUG], cwd=tmp)
    shutil.rmtree(tmp)
else:
    kaggle(['kernels', 'push', '-p', 'engine'], cwd=HERE.parent)
