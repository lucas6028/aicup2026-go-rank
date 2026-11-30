"""rank-031: private Kaggle dataset `aicup2026-go-r31-base` = the base encoders that train_sym.py fine-tunes.

    python -X utf8 kaggle/r31/push_base.py [--create] "<version message>"

Flat files; '__SL__' is a path separator (kaggle/r24/kernel/r24_run.py rebuilds data/sid/<run>/... from them when a job
spec lists  "datasets": ["haoping6028/aicup2026-go-r31-base"],
            "inputs": [{"marker": "data__SL__sid__SL__sid_val_d20__SL__classes.txt", "to": "."}]).
Per run: best.pth, classes.txt, train_gids.npy, val_gids.npy (train_sym.py --init checks the last three).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

T2 = Path(__file__).resolve().parent.parent.parent
USER, SLUG = 'haoping6028', 'aicup2026-go-r31-base'
KAGGLE = ['uvx', '--with', 'six', 'kaggle']
RUNS = ['sid_%s_%s' % (c, m) for c in ('val', 'xdev', 'xho', 'all') for m in ('d20', 'w192')]
FILES = ['best.pth', 'classes.txt', 'train_gids.npy', 'val_gids.npy']

opts = [a for a in sys.argv[1:] if a.startswith('--')]
msg = [a for a in sys.argv[1:] if not a.startswith('--')][0]
tmp = Path(tempfile.mkdtemp(prefix='kaggle_base_'))
stage = tmp / SLUG
stage.mkdir()
for r in RUNS:
    for f in FILES:
        src = T2 / 'data' / 'sid' / r / f
        assert src.exists(), src
        dst = stage / ('data__SL__sid__SL__%s__SL__%s' % (r, f))
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy(src, dst)
(stage / 'dataset-metadata.json').write_text(json.dumps({'title': SLUG, 'id': '%s/%s' % (USER, SLUG), 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
print('staged %d files, %.1f MB' % (len(RUNS) * len(FILES), sum(p.stat().st_size for p in stage.iterdir()) / 1e6), flush=True)
cmd = KAGGLE + (['datasets', 'create', '-p', SLUG] if '--create' in opts else ['datasets', 'version', '-p', SLUG, '-m', msg])
print('$', ' '.join(cmd), flush=True)
subprocess.run(cmd, cwd=tmp, check=True)
shutil.rmtree(tmp)
