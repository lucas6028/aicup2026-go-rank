"""Generate the two L1 kernels (rank-018 engine kernel with maxVisits = 8) into kaggle/engine8/{a,b}/.
A = calib + dev, B = holdout + test.  Run from Task2_Project/:  python -X utf8 kaggle/engine8/build.py
Push commands are in logs/trials/rank-018-engine-pointloss/notes.md (NOT pushed until the user OKs the Kaggle quota)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

HEAD = r'''"""rank-018 L1 (A12): engine move-quality features at maxVisits = 8, kernel @TAG@ (splits @SPLITS@), 2 x T4.

Only change vs the rank-018 1-visit kernel: --visits 8. Net, windows(), komi, rules, features unchanged.
Search config: 1 search thread per analysis thread, nnRandomize=false, rootNumSymmetriesToSample=1, no root noise, so each position's search
is single-threaded and does not depend on the other queries; results still differ by about 0.05 point (mean) between reruns because of
FP16 batching and the NN cache (measured on the PC: mean |score diff| 0.047, loss_mean correlation 0.99996).
Speed guard: the first chunk of each worker must run at >= ABORT_EPS evals/s, else the worker ABORTS (exit 5; nothing is shrunk).
Wall budget: @BUDGET_H@ h hard (each split gets --max-minutes = what is left; partial files stay in /kaggle/working/out).
Outputs: /kaggle/working/out/engine8_<split>_s<i>of2.npz (+ .partial.npz while running), merged locally with engine_feats.py merge.
"""
import glob
import gzip
import hashlib
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

SPLITS = @SPLITS_LIST@
ABORT_EPS = 48.0          # evals/s per T4 below which a kernel cannot finish in ~6 h (A: 2.08M positions, B: 1.91M, 2 workers)
ASSUME_EPS = 70.0         # planning rate per T4 (about 1/8 of the 1-visit rate of 540); the real rate is printed
BUDGET_MIN = @BUDGET_H@ * 60
CHUNK_EVALS = 40000
'''

BODY = r'''
IN = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/engine_feats.py', recursive=True))))
W = '/kaggle/working'
OUT = W + '/out'
os.makedirs(OUT, exist_ok=True)
print('input', IN, sorted(os.listdir(IN)), flush=True)
t_start = time.time()


def prep_model(in_dir, out_path):
    """Kaggle unpacks uploaded .gz files into a directory net.bin/model.bin; find the file by the SHA-256 of the RAW net and re-gzip it."""
    want = '46a623a366ef6ef423fa2055f1b094fd8f64c518c065e7d254a9e0829c192c5c'   # gunzip of kata1-b18c384nbt-s9996604416-d4316597426 (gz sha 9d7a6afe...)
    data = None
    for dp, dn, fn in os.walk(in_dir):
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

CFG = ('logToStderr = false\nreportAnalysisWinratesAs = BLACK\nmaxVisits = 8\nignorePreRootHistory = false\n'
       'rootNumSymmetriesToSample = 1\nnumAnalysisThreads = 128\nnumSearchThreadsPerAnalysisThread = 1\n'
       'nnMaxBatchSize = 64\nnnCacheSizePowerOfTwo = 18\nnnMutexPoolSizePowerOfTwo = 14\nnnRandomize = false\n'
       'numNNServerThreadsPerModel = 2\ncudaUseFP16 = true\ncudaUseNHWC = true\nlogDir = %s/kglogs%d\n')

n_pos = {'calib': 936000, 'dev': 1148000, 'holdout': 1098000, 'test': 815000}
est = sum(n_pos[s] for s in SPLITS) / 2.0 / ASSUME_EPS / 3600
print('ESTIMATE: %s ~%.2f h wall at %.0f evals/s per T4 (%.1f GPU-h); abort floor %.0f evals/s; budget %.1f h'
      % (SPLITS, est, ASSUME_EPS, est * 2, ABORT_EPS, BUDGET_MIN / 60), flush=True)
rcs = [None, None]


def worker(i):
    cfg = '%s/cfg%d.cfg' % (W, i)
    open(cfg, 'w').write(CFG % (W, i))
    env = dict(base_env, CUDA_VISIBLE_DEVICES=str(i), ENGINE_CFG=cfg)
    log = open('%s/worker%d.log' % (OUT, i), 'w')
    rc = 0
    for sp in SPLITS:
        left = BUDGET_MIN - (time.time() - t_start) / 60
        if left < 5:
            print('worker %d: no time left for %s' % (i, sp), file=log, flush=True)
            rc = 4
            break
        cmd = ['python', IN + '/engine_feats.py', 'run', '--split', sp, '--shard', '%d/2' % i, '--visits', '8',
               '--chunk-evals', str(CHUNK_EVALS), '--min-eps', '0', '--abort-eps', str(ABORT_EPS), '--assume-eps', str(ASSUME_EPS),
               '--max-minutes', '%.1f' % left, '--stall-s', '900', '--out', '%s/engine8_%s.npz' % (OUT, sp)]
        if sp == 'calib':
            cmd.append('--gate')
        r = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=W)
        rc = r.returncode
        if rc != 0:
            break
    rcs[i] = rc


ths = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
t0 = time.time()
for t in ths:
    t.start()
while any(t.is_alive() for t in ths):
    time.sleep(300)
    for i in range(2):
        tail = open('%s/worker%d.log' % (OUT, i)).read().strip().splitlines()[-1:]
        print('%.0f min worker%d: %s' % ((time.time() - t0) / 60, i, tail), flush=True)
print('exit codes', rcs, 'elapsed %.1f min (setup %.1f)' % ((time.time() - t0) / 60, (t0 - t_start) / 60), flush=True)
for d in (W + '/kg', W + '/' + zname):
    shutil.rmtree(d) if os.path.isdir(d) else os.remove(d)
sys.exit(max(rcs))
'''

META = {"language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": [], "dataset_sources": ["haoping6028/aicup2026-go-engine8-data"],
        "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}

for tag, splits in (('a', ['calib', 'dev']), ('b', ['holdout', 'test'])):
    d = HERE / tag
    d.mkdir(exist_ok=True)
    head = (HEAD.replace('@TAG@', tag.upper()).replace('@SPLITS@', '+'.join(splits)).replace('@SPLITS_LIST@', repr(splits))
            .replace('@BUDGET_H@', '5.75'))
    code = head + BODY
    (d / 'run.py').write_text(code, encoding='utf-8')
    slug = 'aicup2026-go-engine8%s-run' % tag
    (d / 'kernel-metadata.json').write_text(json.dumps(dict(META, id='haoping6028/' + slug, title=slug, code_file='run.py'), indent=2),
                                            encoding='utf-8')
    compile(code, str(d / 'run.py'), 'exec')
    print('built', d, slug)
