"""rank-024: stage the code dataset `aicup2026-go-r24-src` with a job list, then push the runner kernel.

    python -X utf8 kaggle/r24/push.py <jobs.json> "<version message>" [--create] [--no-kernel] [--kernel <slug>]

jobs.json: {"jobs": {"0": [[args...], ...], "1": [...]}, "delete": ["last.pth"], "files": ["extra/relative/path", ...],
            "datasets": ["haoping6028/<other dataset>"], "inputs": [{"marker": "<file name in it>", "to": "data/x"}]}
Each args list is run as `python -X utf8 <args>` from the rebuilt Task2_Project; {W} = /kaggle/working.
Always staged: src/{oppid,go_data,evalkit}.py, src/sid, src/cnn_v2, src/permove, src/fpp, data/players_v2.csv,
data/pools_v2.csv, data/train_hd.csv, logs/trials/rank-015-permove/calib_players.csv.
"""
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
USER = 'haoping6028'
KAGGLE = ['uvx', '--with', 'six', 'kaggle']
ALWAYS = ['src/oppid.py', 'src/go_data.py', 'src/evalkit.py', 'data/players_v2.csv', 'data/pools_v2.csv', 'data/train_hd.csv',
          'logs/trials/rank-015-permove/calib_players.csv']
DIRS = ['src/sid', 'src/cnn_v2', 'src/permove', 'src/fpp']


def kaggle(args, cwd):
    print('$', ' '.join(KAGGLE + args), flush=True)
    subprocess.run(KAGGLE + args, cwd=cwd, check=True)


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    msg = sys.argv[2]
    opts = sys.argv[3:]
    slug = 'aicup2026-go-r24-src'
    files = list(ALWAYS) + list(spec.get('files', []))
    for d in DIRS:
        files += [str(p.relative_to(T2)).replace('\\', '/') for p in sorted((T2 / d).glob('*.py'))]
    tmp = Path(tempfile.mkdtemp(prefix='kaggle_'))
    stage = tmp / slug
    stage.mkdir()
    for rel in files:
        dst = stage / rel.replace('/', '__SL__')
        try:
            os.link(T2 / rel, dst)
        except OSError:
            shutil.copy(T2 / rel, dst)
    cfg = {k: v for k, v in spec.items() if k != 'files'}
    cfg['staged'] = time.strftime('%Y-%m-%d %H:%M:%S')
    (stage / 'dataset-metadata.json').write_text(json.dumps(
        {'title': slug, 'id': '%s/%s' % (USER, slug), 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
    print('staged %d files, %.1f MB' % (len(files) + 1, sum(p.stat().st_size for p in stage.iterdir()) / 1e6))
    if '--no-dataset' in opts:                            # code unchanged since the last push: only a new kernel version
        pass
    elif '--create' in opts:
        kaggle(['datasets', 'create', '-p', slug], cwd=tmp)
    else:
        kaggle(['datasets', 'version', '-p', slug, '-m', msg], cwd=tmp)
    shutil.rmtree(tmp)
    if '--no-kernel' in opts:
        return
    kslug = opts[opts.index('--kernel') + 1] if '--kernel' in opts else 'aicup2026-go-r24-run'
    ktmp = Path(tempfile.mkdtemp(prefix='kaggle_k_'))
    kd = ktmp / 'kernel'
    shutil.copytree(HERE / 'kernel', kd)
    meta = json.loads((kd / 'kernel-metadata.json').read_text())
    meta['id'] = '%s/%s' % (USER, kslug)
    meta['title'] = kslug
    meta['dataset_sources'] += spec.get('datasets', [])
    (kd / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2))
    script = (kd / 'r24_run.py').read_text(encoding='utf8')
    assert "'''__CFG__'''" in script and "'''" not in json.dumps(cfg)
    (kd / 'r24_run.py').write_text(script.replace('__CFG__', json.dumps(cfg)), encoding='utf8')
    for _ in range(0 if '--no-dataset' in opts else 40):  # wait until the new dataset version is ready
        time.sleep(15)
        r = subprocess.run(KAGGLE + ['datasets', 'status', '%s/%s' % (USER, slug)], capture_output=True, text=True)
        print('dataset status:', r.stdout.strip(), flush=True)
        if 'ready' in r.stdout:
            break
    time.sleep(20)
    kaggle(['kernels', 'push', '-p', 'kernel'], cwd=ktmp)
    shutil.rmtree(ktmp)


if __name__ == '__main__':
    main()
