"""rank-024 generic Kaggle job runner (2 x T4): rebuilds Task2_Project/{src,data,logs} under /tmp/t2 and runs the
command lists of r24_config.json, one list per GPU, in parallel.

Inputs (private datasets, account haoping6028):
  aicup2026-go-packed    train/test moves+cap arrays, train_games.csv, test_games.csv, SHA256SUMS.txt
  aicup2026-go-r24-src   flat files; '__SL__' in a file name is a path separator (src__SL__sid__SL__train.py -> src/sid/train.py)
The job list CFG_JSON = {"jobs": {"0": [[cmd...], ...], "1": [...]}} is written into this script by push.py;
{W} = /kaggle/working.
Outputs: whatever the commands write under /kaggle/working, and log_gpu<k>.txt.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

CFG_JSON = r'''__CFG__'''          # filled in by push.py: the job list is part of the kernel version, not of the dataset
T0 = time.time()
INP, W, T2 = Path('/kaggle/input'), Path('/kaggle/working'), Path('/tmp/t2')


def log(msg):
    print('[%6.1f min] %s' % ((time.time() - T0) / 60, msg), flush=True)


packed = next(INP.rglob('SHA256SUMS.txt')).parent
srcds = next(INP.rglob('src__SL__oppid.py')).parent
cfg = json.loads(CFG_JSON)
log('packed %s | src %s' % (packed, srcds))
log(json.dumps(cfg))
subprocess.run(['nvidia-smi'], check=False)
for f in srcds.iterdir():
    if '__SL__' in f.name:
        dst = T2 / f.name.replace('__SL__', '/')
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
(T2 / 'data').mkdir(parents=True, exist_ok=True)
for f in packed.iterdir():
    if f.suffix in ('.npy', '.csv'):
        os.symlink(f, T2 / 'data' / f.name)
for extra in cfg.get('inputs', []):                      # other datasets: every file is linked into <to>/
    d = next(INP.rglob(extra['marker'])).parent          # ('__SL__' in a file name is a path separator there too: rank-031)
    (T2 / extra['to']).mkdir(parents=True, exist_ok=True)
    for f in d.iterdir():
        dst = T2 / extra['to'] / f.name.replace('__SL__', '/')
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.symlink(f, dst)
log('tree: %s' % sorted(str(p.relative_to(T2)) for p in T2.rglob('*') if p.is_file() or p.is_symlink()))
failed = []
KEYS = ('EPOCH', 'DONE', 'Error', 'error', 'GUARD', 'CLASSES', 'LEAVE-OUT', 'games/s', 'pos/s', 'sides/s', 'wrote', 'saved')


def worker(gpu, jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUTF8='1')
    with open(W / ('log_gpu%s.txt' % gpu), 'a', encoding='utf8') as fh:
        for cmd in jobs:
            cmd = [c.replace('{W}', str(W)) for c in cmd]
            log('GPU %s RUN %s' % (gpu, ' '.join(cmd)))
            fh.write('=== %s\n' % ' '.join(cmd))
            fh.flush()
            p = subprocess.Popen([sys.executable, '-X', 'utf8'] + cmd, cwd=T2, env=env, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, bufsize=1)
            k = 0
            for line in p.stdout:
                fh.write(line)
                fh.flush()
                if any(s in line for s in KEYS):
                    k += 1
                    if 'games/s' not in line and 'pos/s' not in line and 'sides/s' not in line or k % 5 == 0:
                        print('gpu%s| %s' % (gpu, line), end='', flush=True)
            if p.wait() != 0:
                failed.append((gpu, cmd, p.returncode))
                log('GPU %s FAILED (exit %d): %s' % (gpu, p.returncode, ' '.join(cmd)))
                return
    log('GPU %s: all jobs done' % gpu)


th = [threading.Thread(target=worker, args=(k, v)) for k, v in cfg['jobs'].items()]
for t in th:
    t.start()
for t in th:
    t.join()
for pat in cfg.get('delete', []):
    for f in W.rglob(pat):
        f.unlink()
log('outputs: %s' % sorted('%s (%.1f MB)' % (p.relative_to(W), p.stat().st_size / 1e6) for p in W.rglob('*') if p.is_file()))
if failed:
    raise SystemExit('failed jobs: %s' % failed)
log('ALL DONE')
