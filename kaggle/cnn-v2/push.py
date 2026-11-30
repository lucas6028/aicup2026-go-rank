"""Stage and push the rank-013 Kaggle datasets / kernel (account haoping6028, `uvx --with six kaggle`).

Run from Task2_Project/:
    python -X utf8 kaggle/cnn-v2/push.py packed   [--version "msg"]   # aicup2026-go-packed (static, ~1 GB)
    python -X utf8 kaggle/cnn-v2/push.py src --budget-h 7.0 [--use-hd] [--version "msg"]   # code + small CSVs
    python -X utf8 kaggle/cnn-v2/push.py kernel                         # push kaggle/cnn-v2 kernel (GPU)

Files are hard-linked (same volume) into a staging folder in the system temp dir; the Kaggle CLI needs a bare
folder name for -p, so it runs with cwd = the staging parent.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
T2 = HERE.parent.parent
DATA = T2 / 'data'
USER = 'haoping6028'
PACKED_FILES = ['train_moves.npy', 'train_cap.npy', 'train_games.csv', 'test_moves.npy', 'test_cap.npy',
                'test_games.csv']
META_FILES = ['players_v2.csv', 'pools_v2.csv', 'train_drop.csv']
KAGGLE = ['uvx', '--with', 'six', 'kaggle']


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def kaggle(args, cwd):
    print('$', ' '.join(KAGGLE + args), flush=True)
    t = time.time()
    subprocess.run(KAGGLE + args, cwd=cwd, check=True)
    print('took %.1f min' % ((time.time() - t) / 60), flush=True)


def push_dataset(slug, files, extra_text, version):
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    stage = tmp / slug
    stage.mkdir()
    for name, src in files.items():
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        link(src, stage / name)
    for name, text in extra_text.items():
        (stage / name).write_text(text, encoding='utf8')
    (stage / 'dataset-metadata.json').write_text(json.dumps(
        {'title': slug, 'id': '%s/%s' % (USER, slug), 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    total = sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
    print('staged %s: %d files, %.1f MB' % (stage, len(list(stage.rglob('*'))), total / 1e6), flush=True)
    if version:
        kaggle(['datasets', 'version', '-p', slug, '-m', version], cwd=tmp)
    else:
        kaggle(['datasets', 'create', '-p', slug], cwd=tmp)
    shutil.rmtree(tmp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['packed', 'src', 'kernel'])
    ap.add_argument('--version', default=None, help='new version of an existing dataset, with this message')
    ap.add_argument('--budget-h', type=float, default=7.0)
    ap.add_argument('--max-epochs', type=float, default=6.0)
    ap.add_argument('--use-hd', action='store_true')
    ap.add_argument('--probe', action='store_true', help='kernel runs the short T4 probe instead of the full run')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--dp', type=int, default=0, help='DataParallel for training (probe 2: slower on Kaggle 2xT4)')
    ap.add_argument('--name', default='cnn_v2', help='output prefix (run 2: cnn_v2b)')
    ap.add_argument('--seed', type=int, default=2026, help='init/shuffle seed (the ival split stays at 2026)')
    ap.add_argument('--hard-stop-h', type=float, default=None, help='default budget * 1.12')
    ap.add_argument('--ref-train-gids', default=None, help="npy of a previous run's train gids: kernel asserts equality")
    ap.add_argument('--extra', default='', help='more train.py args, space-separated')
    a = ap.parse_args()
    if a.what == 'packed':
        files = {n: DATA / n for n in PACKED_FILES}
        sums = ''.join('%s *%s\n' % (sha256(p), n) for n, p in files.items())
        print(sums)
        push_dataset('aicup2026-go-packed', files, {'SHA256SUMS.txt': sums}, a.version)
    elif a.what == 'src':
        meta = {n: DATA / n for n in list(META_FILES) + (['train_hd.csv'] if a.use_hd else [])}
        meta['calib_players.csv'] = T2 / 'logs' / 'trials' / 'rank-015-permove' / 'calib_players.csv'
        extra = ['--seed', str(a.seed)] + a.extra.split()
        if a.ref_train_gids:
            meta['ref_train_gids.npy'] = Path(a.ref_train_gids)
            extra += ['--expect-train-gids', 'data/ref_train_gids.npy']
        files = dict(meta)
        files['go_data.py'] = T2 / 'src' / 'go_data.py'
        files['evalkit.py'] = T2 / 'src' / 'evalkit.py'
        for p in sorted((T2 / 'src' / 'cnn_v2').glob('*.py')):     # flat: the kernel puts them in src/cnn_v2/
            assert p.name not in files
            files[p.name] = p
        cfg = {'budget_h': a.budget_h, 'max_epochs': a.max_epochs,
               'hard_stop_h': a.hard_stop_h or round(a.budget_h * 1.12, 2),
               'use_hd': a.use_hd, 'probe': a.probe, 'name': a.name,
               'train_extra': ['--batch', str(a.batch), '--dp', str(a.dp), '--exclude-csv', 'data/calib_players.csv']
               + extra,
               'sha256_meta': {n: sha256(p) for n, p in meta.items()},
               'staged': time.strftime('%Y-%m-%d %H:%M:%S')}
        print(json.dumps(cfg, indent=1))
        push_dataset('aicup2026-go-cnnv2-src', files, {'run_config.json': json.dumps(cfg, indent=1)}, a.version)
    else:
        kaggle(['kernels', 'push', '-p', 'cnn-v2'], cwd=HERE.parent)


if __name__ == '__main__':
    sys.exit(main())
