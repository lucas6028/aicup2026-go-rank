"""rank-018 engine move-quality run on Kaggle: strong KataGo net (raw, 1 visit) on 2 T4s.

Worker i (GPU i) runs shard i/2 of calib (with a sanity gate after its first chunk), dev, holdout, test via
src/engine_feats.py. Outputs: /kaggle/working/out/engine_<split>_s<i>of2.npz (+ logs); merged locally.
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile

IN = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/engine_feats.py', recursive=True))))
W = '/kaggle/working'
OUT = W + '/out'
os.makedirs(OUT, exist_ok=True)
print('input', IN, sorted(os.listdir(IN)), flush=True)
t_start = time.time()

def prep_model(in_dir, out_path):
    """Kaggle unpacks uploaded .gz files, so the net may arrive as net.bin (raw) or net.bin.gz. Verify the SHA-256 of the
    RAW network (46a623a3... = gunzip of the katagotraining.org file, whose own SHA is 9d7a6afe...) and write a .bin.gz."""
    import gzip
    want = '46a623a366ef6ef423fa2055f1b094fd8f64c518c065e7d254a9e0829c192c5c'
    data = None
    for dp, dn, fn in os.walk(in_dir):        # Kaggle may turn net.bin.gz into a DIRECTORY net.bin/ holding model.bin
        for f in sorted(fn):
            q = os.path.join(dp, f)
            if os.path.getsize(q) < 50e6:
                continue
            raw = open(q, 'rb').read()
            if raw[:2] == bytes([0x1f, 0x8b]):
                raw = gzip.decompress(raw)
            sha = hashlib.sha256(raw).hexdigest()
            print('candidate', q, len(raw), sha, flush=True)
            if sha == want:
                data = raw
    assert data is not None, 'no file in %s has the expected raw SHA-256' % in_dir
    with gzip.open(out_path, 'wb', compresslevel=1) as f:
        f.write(data)
    return out_path


model = prep_model(IN, W + '/model.bin.gz')
zname = 'katago-v1.18.1-cuda12.8-cudnn9.8.0-linux-x64.zip'
if not os.path.exists(W + '/' + zname):
    urllib.request.urlretrieve('https://github.com/lightvector/KataGo/releases/download/v1.18.1/' + zname, W + '/' + zname)
zipfile.ZipFile(W + '/' + zname).extractall(W + '/kg')
exe = glob.glob(W + '/kg/**/katago', recursive=True)[0]
os.chmod(exe, 0o755)

libdirs = sorted(set(os.path.dirname(p) for p in glob.glob('/usr/local/lib/python3*/**/nvidia/*/lib/*.so*', recursive=True)))
libdirs += [d for d in ('/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu') if os.path.isdir(d)]
base_env = dict(os.environ, APPIMAGE_EXTRACT_AND_RUN='1', ENGINE_DATA=IN, ENGINE_KATAGO=exe, ENGINE_MODEL=model,
                LD_LIBRARY_PATH=':'.join(libdirs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))

CFG = ('logToStderr = false\nreportAnalysisWinratesAs = BLACK\nmaxVisits = 1\nignorePreRootHistory = false\n'
       'rootNumSymmetriesToSample = 1\nnumAnalysisThreads = 128\nnumSearchThreadsPerAnalysisThread = 1\n'
       'nnMaxBatchSize = 64\nnnCacheSizePowerOfTwo = 18\nnnMutexPoolSizePowerOfTwo = 14\nnnRandomize = false\n'
       'numNNServerThreadsPerModel = 2\ncudaUseFP16 = true\ncudaUseNHWC = true\nlogDir = %s/kglogs%d\n')

SPLITS = ['calib', 'dev', 'holdout', 'test']
procs = []
t0 = time.time()
for i in range(2):
    cfg = '%s/cfg%d.cfg' % (W, i)
    open(cfg, 'w').write(CFG % (W, i))
    env = dict(base_env, CUDA_VISIBLE_DEVICES=str(i), ENGINE_CFG=cfg)
    cmd = ' && '.join('python %s/engine_feats.py run --split %s --shard %d/2 --chunk-evals 150000 %s --out %s/engine_%s.npz'
                      % (IN, sp, i, '--gate' if sp == 'calib' else '', OUT, sp) for sp in SPLITS)
    log = open('%s/worker%d.log' % (OUT, i), 'w')
    procs.append(subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=W))
    print('started worker', i, cmd, flush=True)
HARD_S = 2 * 3600
while any(p.poll() is None for p in procs):
    time.sleep(120)
    if time.time() - t_start > HARD_S:
        print('HARD WALL GUARD hit; killing workers', flush=True)
        for p in procs:
            p.kill()
        break
    for i in range(2):
        tail = open('%s/worker%d.log' % (OUT, i)).read().strip().splitlines()[-1:]
        print('%.0f min worker%d: %s' % ((time.time() - t0) / 60, i, tail), flush=True)
print('exit codes', [p.returncode for p in procs], 'elapsed %.1f min (setup %.1f)'
      % ((time.time() - t0) / 60, (t0 - t_start) / 60), flush=True)
for d in (W + '/kg', W + '/' + zname):
    shutil.rmtree(d) if os.path.isdir(d) else os.remove(d)
sys.exit(max(p.returncode for p in procs))
