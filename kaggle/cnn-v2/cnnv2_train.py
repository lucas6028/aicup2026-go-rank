"""rank-013 cnn_v2 on a Kaggle T4: integrity check -> self-test -> train (train_v2 only) -> inference -> npz.

Inputs (private datasets, account haoping6028):
  aicup2026-go-packed      train/test moves+cap arrays, train_games.csv, test_games.csv, SHA256SUMS.txt
  aicup2026-go-cnnv2-src   (flat) go_data.py, evalkit.py, the src/cnn_v2/*.py files, players_v2.csv,
                           pools_v2.csv, train_drop.csv, (train_hd.csv), run_config.json
The Task2_Project layout is rebuilt under /tmp/t2 (src/ + data/ with symlinks), so the code runs unchanged.
Outputs (/kaggle/working): run/ (train.log, history.json, best.pth, last.pth, ival_players.txt, train_gids.npy),
preds/cnn_v2_{dev,holdout,test}.npz, kernel_log.txt.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INP = Path('/kaggle/input')
W = Path('/kaggle/working')
T2 = Path('/tmp/t2')
LOG = open(W / 'kernel_log.txt', 'a', encoding='utf8')


def log(msg):
    line = '[%6.1f min] %s' % ((time.time() - T0) / 60, msg)
    print(line, flush=True)
    LOG.write(line + '\n')
    LOG.flush()


def run(args):
    log('RUN ' + ' '.join(map(str, args)))
    p = subprocess.Popen([sys.executable, '-X', 'utf8'] + [str(a) for a in args], cwd=T2,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end='', flush=True)
        LOG.write(line)
    LOG.flush()
    if p.wait() != 0:
        raise SystemExit('step failed: %s (exit %d)' % (args[0], p.returncode))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


packed = next(INP.rglob('SHA256SUMS.txt')).parent
srcds = next(INP.rglob('run_config.json')).parent
cfg = json.loads((srcds / 'run_config.json').read_text())
log('packed: %s | src: %s | config: %s' % (packed, srcds, cfg))
subprocess.run(['nvidia-smi'], check=False)

# ---- rebuild Task2_Project/{src,data}
(T2 / 'src' / 'cnn_v2').mkdir(parents=True, exist_ok=True)
(T2 / 'data').mkdir(parents=True, exist_ok=True)
for f in srcds.rglob('*.py'):          # flat in the dataset: go_data/evalkit -> src/, the rest -> src/cnn_v2/
    dst = T2 / 'src' / ('' if f.name in ('go_data.py', 'evalkit.py') else 'cnn_v2') / f.name
    shutil.copy(f, dst)
for f in list(srcds.glob('*.csv')) + list(srcds.glob('*.npy')):    # small CSVs; ref_train_gids.npy (run 2)
    shutil.copy(f, T2 / 'data' / f.name)
for f in packed.iterdir():
    if f.suffix in ('.npy', '.csv'):
        os.symlink(f, T2 / 'data' / f.name)
log('src: %s' % sorted(str(p.relative_to(T2)) for p in (T2 / 'src').rglob('*.py')))
log('data: %s' % sorted(p.name for p in (T2 / 'data').iterdir()))

# ---- integrity: every data file against the SHA-256 computed on the PC
expect = {}
for line in (packed / 'SHA256SUMS.txt').read_text().splitlines():
    h, name = line.split()
    expect[name.lstrip('*')] = h
expect.update(cfg['sha256_meta'])
for name, h in sorted(expect.items()):
    got = sha256(T2 / 'data' / name)
    log('sha256 %-18s %s %s' % (name, got[:16], 'OK' if got == h else 'MISMATCH (expected %s)' % h[:16]))
    assert got == h, 'SHA-256 mismatch for ' + name

# ---- self-test on the GPU, then train, then predict
run(['src/cnn_v2/selftest.py', '--cuda', '--games', '24'])
hd = ['--hd-csv', 'data/train_hd.csv'] if cfg.get('use_hd') else []
if cfg.get('probe'):
    # T4 probe: speed of the candidate settings, then a few-minute end-to-end train + inference on a small slice
    for extra in ([], ['--dp'], ['--dp', '--batch', '512']):
        run(['src/cnn_v2/bench.py', '--batch', '256', '--steps', '30'] + extra)
    run(['src/cnn_v2/train.py', '--out', W / 'probe', '--player-frac', '0.03', '--budget-h', '0.1',
         '--max-epochs', '3', '--warmup', '100', '--measure-at', '150', '--ival-max-games', '5000'] + hd)
    run(['src/cnn_v2/infer.py', '--ckpt', W / 'probe' / 'best.pth', '--out', W / 'probe', '--name', 'probe',
         '--splits', 'dev', 'test', '--pool', 'core', '--syms', '8'] + hd)
    for p in (W / 'probe').glob('*.pth'):
        p.unlink()
    log('PROBE DONE %.2f h' % ((time.time() - T0) / 3600))
    raise SystemExit(0)
run(['src/cnn_v2/train.py', '--out', W / 'run', '--budget-h', cfg['budget_h'], '--max-epochs', cfg['max_epochs'],
     '--hard-stop-h', cfg['hard_stop_h']] + hd + cfg.get('train_extra', []))
# test first (smallest, needed for submissions), then dev, holdout (full pools), 8 symmetries; calib separately so
# a problem there cannot cost the main outputs
NAME = cfg.get('name', 'cnn_v2')
run(['src/cnn_v2/infer.py', '--ckpt', W / 'run' / 'best.pth', '--out', W / 'preds', '--name', NAME,
     '--splits', 'test', 'dev', 'holdout', '--pool', 'full', '--syms', '8'] + hd)
try:
    run(['src/cnn_v2/infer.py', '--ckpt', W / 'run' / 'best.pth', '--out', W / 'preds', '--name', NAME,
         '--splits', 'calib', '--syms', '8', '--calib-csv', 'data/calib_players.csv'] + hd)
except SystemExit as e:
    log('calib inference FAILED (%s); main outputs are unaffected' % e)
for p in sorted(W.rglob('*')):
    if p.is_file():
        log('%-40s %8.1f MB' % (p.relative_to(W), p.stat().st_size / 1e6))
log('TOTAL %.2f h' % ((time.time() - T0) / 3600))
