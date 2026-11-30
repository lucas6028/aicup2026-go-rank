"""rank-014 calib run on Kaggle: humanSL features for the calib pool, on both T4s.

Every split is cut into 2 shards (every 2nd game); worker i runs its shard of test, dev, holdout in turn on
GPU i with src/humansl_feats.py (same recipe as the PC code; see logs/trials/rank-014-humansl-features/notes.md).
Outputs: /kaggle/working/out/humansl_<split>_s<i>of2.npz (+ logs); merged locally by merge_shards.py.
"""
import glob
import hashlib
import os
import subprocess
import sys
import time
import urllib.request
import zipfile

CODE = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/humansl_feats.py', recursive=True))))
IN = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/calib_pool.csv', recursive=True))))
W = '/kaggle/working'
OUT = W + '/out'
os.makedirs(OUT, exist_ok=True)
print('code', CODE, 'data', IN, sorted(os.listdir(IN)), flush=True)


def get(url, dst):
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst)
    return dst


model = get('https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz',
            W + '/model.bin.gz')
sha = hashlib.sha256(open(model, 'rb').read()).hexdigest()
print('model sha256', sha, flush=True)
assert sha.startswith('637746e4')
zname = 'katago-v1.18.1-cuda12.8-cudnn9.8.0-linux-x64.zip'
get('https://github.com/lightvector/KataGo/releases/download/v1.18.1/' + zname, W + '/' + zname)
zipfile.ZipFile(W + '/' + zname).extractall(W + '/kg')
exe = glob.glob(W + '/kg/**/katago', recursive=True)[0]
os.chmod(exe, 0o755)

libdirs = sorted(set(os.path.dirname(p) for p in glob.glob('/usr/local/lib/python3*/**/nvidia/*/lib/*.so*', recursive=True)))
libdirs += [d for d in ('/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu') if os.path.isdir(d)]
base_env = dict(os.environ, APPIMAGE_EXTRACT_AND_RUN='1', HUMANSL_DATA=IN, HUMANSL_KATAGO=exe, HUMANSL_MODEL=model,
                LD_LIBRARY_PATH=':'.join(libdirs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))

CFG = ('logToStderr = false\nreportAnalysisWinratesAs = BLACK\nmaxVisits = 1\nignorePreRootHistory = false\n'
       'rootNumSymmetriesToSample = 1\nnumAnalysisThreads = 128\nnumSearchThreadsPerAnalysisThread = 1\n'
       'nnMaxBatchSize = 64\nnnCacheSizePowerOfTwo = 18\nnnMutexPoolSizePowerOfTwo = 14\nnnRandomize = true\n'
       'numNNServerThreadsPerModel = 2\ncudaUseFP16 = true\ncudaUseNHWC = true\nlogDir = %s/kglogs%d\n')

procs = []
t0 = time.time()
for i in range(2):
    cfg = '%s/cfg%d.cfg' % (W, i)
    open(cfg, 'w').write(CFG % (W, i))
    env = dict(base_env, CUDA_VISIBLE_DEVICES=str(i), HUMANSL_CFG=cfg)
    cmd = ' && '.join('python %s/humansl_feats.py --split calib --gids-csv %s/calib_pool.csv --shard %d/2 --chunk-evals 100000 --out %s/humansl_calib.npz'
                      % (CODE, IN, i, OUT) for sp in ('calib',))
    log = open('%s/worker%d.log' % (OUT, i), 'w')
    procs.append(subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=W))
    print('started worker', i, cmd, flush=True)
while any(p.poll() is None for p in procs):
    time.sleep(120)
    for i in range(2):
        tail = open('%s/worker%d.log' % (OUT, i)).read().strip().splitlines()[-1:]
        print('%.0f min worker%d: %s' % ((time.time() - t0) / 60, i, tail), flush=True)
print('exit codes', [p.returncode for p in procs], 'elapsed %.1f min' % ((time.time() - t0) / 60), flush=True)
for f in glob.glob(OUT + '/*.partial.npz'):
    os.remove(f)
import shutil
for d in glob.glob(W + '/kg') + [W + '/' + zname]:
    shutil.rmtree(d) if os.path.isdir(d) else os.remove(d)
sys.exit(max(p.returncode for p in procs))
