"""Stage / push the L1 (maxVisits = 8) engine8 dataset and kernels. NOTHING here runs until the user OKs the Kaggle quota.

From Task2_Project/:
    python -X utf8 kaggle/engine8/build.py                                  # writes kaggle/engine8/{a,b}/
    python -X utf8 kaggle/engine8/push.py stage DIR --net NET.bin.gz        # local staging only (no upload), prints sizes
    python -X utf8 kaggle/engine8/push.py data --net NET.bin.gz             # uploads dataset aicup2026-go-engine8-data
    python -X utf8 kaggle/engine8/push.py kernel a|b                        # pushes aicup2026-go-engine8a-run / ...8b-run
NET.bin.gz = kata1-b18c384nbt-s9996604416-d4316597426.bin.gz (gz SHA-256 9d7a6afe...; the kernel checks the raw SHA 46a623a3...).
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
SLUG = 'aicup2026-go-engine8-data'


def stage(st, net):
    st.mkdir(parents=True, exist_ok=True)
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
    if net:
        shutil.copy(net, st / 'net.bin.gz')
    (st / 'dataset-metadata.json').write_text(json.dumps(
        {'title': SLUG, 'id': 'haoping6028/' + SLUG, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    print('staged', st, round(sum(p.stat().st_size for p in st.iterdir()) / 1e6, 1), 'MB; train games', len(gids), flush=True)


def kaggle(args, cwd):
    print('$', ' '.join(KAGGLE + args), flush=True)
    subprocess.run(KAGGLE + args, cwd=cwd, check=True)


net = sys.argv[sys.argv.index('--net') + 1] if '--net' in sys.argv else None
if sys.argv[1] == 'stage':
    stage(Path(sys.argv[2]) / SLUG, net)
elif sys.argv[1] == 'data':
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    stage(tmp / SLUG, net)
    kaggle(['datasets', 'create', '-p', SLUG], cwd=tmp)
    shutil.rmtree(tmp)
elif sys.argv[1] == 'kernel':
    kaggle(['kernels', 'push', '-p', 'engine8/' + sys.argv[2]], cwd=HERE.parent)
