"""Stage and push the humansl Kaggle dataset / kernel (account haoping6028, `uvx --with six kaggle`).

Run from Task2_Project/:
    python -X utf8 kaggle/humansl/push.py data [--version "msg"]
    python -X utf8 kaggle/humansl/push.py kernel
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
T2 = HERE.parent.parent
KAGGLE = ['uvx', '--with', 'six', 'kaggle']
SLUG = 'aicup2026-go-humansl-data'


def kaggle(args, cwd):
    print('$', ' '.join(KAGGLE + args), flush=True)
    subprocess.run(KAGGLE + args, cwd=cwd, check=True)


if sys.argv[1] == 'data':
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    st = tmp / SLUG
    st.mkdir()
    cols = [c for c in ['gid', 'color', 'hd', 'n_moves', 'start'] if True]
    pd.read_csv(T2 / 'data/test_games.csv')[cols].to_csv(st / 'test_games.csv', index=False)
    shutil.copy(T2 / 'data/test_moves.npy', st / 'test_moves.npy')
    for extra in ('data/humansl/probe_ref.npz', 'src/humansl_feats.py', 'src/go_data.py'):
        if (T2 / extra).exists():
            shutil.copy(T2 / extra, st / Path(extra).name)
    for extra in sys.argv[2:]:
        if extra.startswith('--file='):
            shutil.copy(T2 / extra[7:], st / Path(extra[7:]).name)
    (st / 'dataset-metadata.json').write_text(json.dumps(
        {'title': SLUG, 'id': 'haoping6028/' + SLUG, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    if '--version' in sys.argv:
        kaggle(['datasets', 'version', '-p', SLUG, '-m', sys.argv[sys.argv.index('--version') + 1]], cwd=tmp)
    else:
        kaggle(['datasets', 'create', '-p', SLUG], cwd=tmp)
    shutil.rmtree(tmp)
elif sys.argv[1] == 'rundata':
    import numpy as np
    slug = 'aicup2026-go-humansl-rundata'
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    st = tmp / slug
    st.mkdir()
    pools = pd.read_csv(T2 / 'data/pools_v2.csv')
    pools = pools[pools['split'].isin(['dev', 'holdout'])]
    gids = np.unique([int(x) for c in pools['core'].dropna().astype(str) for x in c.split(';') if x])
    tgm = pd.read_csv(T2 / 'data/train_games.csv').set_index('gid').loc[gids].reset_index()
    mv = np.load(T2 / 'data/train_moves.npy', mmap_mode='r')
    parts, start = [], 0
    for s0, n in zip(tgm['start'], tgm['n_moves']):
        parts.append(np.asarray(mv[int(s0):int(s0) + int(n)]))
    tgm['start'] = np.concatenate([[0], np.cumsum(tgm['n_moves'].to_numpy())[:-1]])
    np.save(st / 'train_moves.npy', np.concatenate(parts).astype(np.int16))
    np.save(st / 'train_cap.npy', np.zeros(1, np.int16))
    tgm[['gid', 'color', 'n_moves', 'start']].to_csv(st / 'train_games.csv', index=False)
    hd = pd.read_csv(T2 / 'data/train_hd.csv').set_index('gid').loc[gids].reset_index()
    hd.to_csv(st / 'train_hd.csv', index=False)
    pools.to_csv(st / 'pools_v2.csv', index=False)
    pd.read_csv(T2 / 'data/test_games.csv')[['gid', 'color', 'hd', 'n_moves', 'start']].to_csv(st / 'test_games.csv', index=False)
    shutil.copy(T2 / 'data/test_moves.npy', st / 'test_moves.npy')
    np.save(st / 'test_cap.npy', np.zeros(1, np.int16))
    shutil.copy(T2 / 'src/humansl_feats.py', st / 'humansl_feats.py')
    shutil.copy(T2 / 'src/go_data.py', st / 'go_data.py')
    (st / 'dataset-metadata.json').write_text(json.dumps(
        {'title': slug, 'id': 'haoping6028/' + slug, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    print('staged', sum(p.stat().st_size for p in st.iterdir()) / 1e6, 'MB; games', len(gids), flush=True)
    if '--version' in sys.argv:
        kaggle(['datasets', 'version', '-p', slug, '-m', sys.argv[sys.argv.index('--version') + 1]], cwd=tmp)
    else:
        kaggle(['datasets', 'create', '-p', slug], cwd=tmp)
    shutil.rmtree(tmp)
elif sys.argv[1] == 'runkernel':
    kaggle(['kernels', 'push', '-p', 'humansl_run'], cwd=HERE.parent)
else:
    kaggle(['kernels', 'push', '-p', 'humansl'], cwd=HERE.parent)
