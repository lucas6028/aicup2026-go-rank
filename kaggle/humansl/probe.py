"""rank-014 probe: can a Kaggle T4 run KataGo humanSL fast, and does it reproduce the PC outputs?

Downloads a Linux KataGo v1.18.1 build + the humanSL net, replays 1000 (game, profile) queries of the
exact humansl_feats.py recipe that the PC already answered (probe_ref.npz), reports evals/s per config and
the agreement with the PC (top-move flag match, mean |dlogp|). Budget well below 0.5 GPU-h.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

IN = os.path.dirname(next(iter(glob.glob('/kaggle/input/**/probe_ref.npz', recursive=True))))
print('input', IN, os.listdir(IN), flush=True)
sys.path.insert(0, IN)
import numpy as np
import pandas as pd
os.environ['HUMANSL_DATA'] = IN
import humansl_feats as hf

W = '/kaggle/working'


def sh(cmd, **kw):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, **kw)
    return (r.stdout + r.stderr).strip()


print(sh('nvidia-smi'), flush=True)


def get(url, dst):
    if not os.path.exists(dst):
        urllib.request.urlretrieve(url, dst)
    return dst


REL = 'https://github.com/lightvector/KataGo/releases/download/v1.18.1/'
model = get('https://github.com/lightvector/KataGo/releases/download/v1.15.0/b18c384nbt-humanv0.bin.gz',
            W + '/model.bin.gz')
print('model sha256', hashlib.sha256(open(model, 'rb').read()).hexdigest()[:16], '(expect 637746e4)', flush=True)

libdirs = sorted(set(os.path.dirname(p) for p in glob.glob('/usr/local/lib/python3*/**/nvidia/*/lib/*.so*', recursive=True)))
libdirs += [d for d in ('/usr/local/cuda/lib64', '/usr/lib/x86_64-linux-gnu') if os.path.isdir(d)]
env = dict(os.environ, APPIMAGE_EXTRACT_AND_RUN='1',
           LD_LIBRARY_PATH=':'.join(libdirs) + ':' + os.environ.get('LD_LIBRARY_PATH', ''))
print('libdirs', libdirs, flush=True)
print(sh('find / -name "libcudnn.so*" 2>/dev/null | head -5; find / -name "libcublas.so*" 2>/dev/null | head -3;'
         ' find / -name "libnvinfer.so*" 2>/dev/null | head -3'), flush=True)

CANDS = ['katago-v1.18.1-cuda12.8-cudnn9.8.0-linux-x64.zip', 'katago-v1.18.1-cuda12.5-cudnn9.8.0-linux-x64.zip',
         'katago-v1.18.1-trt10.9.0-cuda12.8-linux-x64.zip', 'katago-v1.18.1-opencl-linux-x64.zip']


def cfg_text(threads, batch, nnthreads, backend):
    extra = {'cuda': 'numNNServerThreadsPerModel = %d\ncudaUseFP16 = true\ncudaUseNHWC = true\n' % nnthreads,
             'trt': 'numNNServerThreadsPerModel = %d\ntrtUseFP16 = true\n' % nnthreads,
             'opencl': 'openclUseFP16 = true\n'}[backend]
    return ('logDir = %s/kglogs\nlogToStderr = false\nreportAnalysisWinratesAs = BLACK\nmaxVisits = 1\n'
            'ignorePreRootHistory = false\nrootNumSymmetriesToSample = 1\nnumAnalysisThreads = %d\n'
            'numSearchThreadsPerAnalysisThread = 1\nnnMaxBatchSize = %d\nnnCacheSizePowerOfTwo = 18\n'
            'nnMutexPoolSizePowerOfTwo = 14\nnnRandomize = true\n%s') % (W, threads, batch, extra)


ref = np.load(IN + '/probe_ref.npz')
tg = pd.read_csv(IN + '/test_games.csv').set_index('gid')
moves = np.load(IN + '/test_moves.npy')
PROF = hf.PROFILES
N = len(ref['gid'])
queries = []
for i in range(N):
    g = tg.loc[int(ref['gid'][i])]
    mv = moves[int(g['start']):int(g['start']) + int(g['n_moves'])]
    t = [int(x) for x in ref['turns'][i] if x >= 0]
    queries.append((i, mv, t, PROF[int(ref['k'][i])], hf.KOMI[int(g['hd'])]))
slots = [{int(x): j for j, x in enumerate(ref['turns'][i])} for i in range(N)]


def run(exe, cfgfile):
    out_logp = np.full((N, 20), np.nan, np.float32)
    out_top = np.full((N, 20), -1, np.int8)
    errs = []
    p = subprocess.Popen([exe, 'analysis', '-config', cfgfile, '-model', model], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, bufsize=1)
    errbuf = []

    def drain():
        for l in p.stderr:
            errbuf.append(l)
    threading.Thread(target=drain, daemon=True).start()
    cnt = [0]

    def reader():
        for line in p.stdout:
            r = json.loads(line)
            if 'error' in r:
                errs.append(line[:200])
                continue
            if 'warning' in r:
                continue
            i = int(r['id'])
            t = r['turnNumber']
            pol = r.get('humanPolicy') or r['policy']
            pt = int(queries[i][1][t])
            j = slots[i][t]
            out_logp[i, j] = np.log(pol[pt]) if pol[pt] > 0 else np.nan
            out_top[i, j] = int(np.argmax(pol) == pt)
            cnt[0] += 1
    th = threading.Thread(target=reader, daemon=True)
    th.start()
    total = sum(len(q[2]) for q in queries)
    t0 = time.time()
    for i, mv, t, prof, komi in queries:
        p.stdin.write(hf.make_query(str(i), mv, t, prof, komi) + '\n')
    p.stdin.flush()
    while cnt[0] < total and p.poll() is None and not errs and time.time() - t0 < 900:
        time.sleep(0.5)
    el = time.time() - t0
    try:
        p.stdin.close()
        p.wait(timeout=30)
    except Exception:
        p.kill()
    return cnt[0] >= total, cnt[0], total, el, out_logp, out_top, errs, ''.join(errbuf)[-2000:]


best = None
for cand in CANDS:
    backend = 'cuda' if 'cuda' in cand else 'trt' if 'trt' in cand else 'opencl'
    d = W + '/' + cand[:-4]
    try:
        get(REL + cand, W + '/' + cand)
        os.makedirs(d, exist_ok=True)
        zipfile.ZipFile(W + '/' + cand).extractall(d)
        exe = glob.glob(d + '/**/katago', recursive=True)[0]
        os.chmod(exe, 0o755)
    except Exception as e:
        print('!! download/unpack failed', cand, e, flush=True)
        continue
    print('=== candidate', cand, 'exe', exe, flush=True)
    print('ldd missing:', sh('ldd %s | grep -i "not found"' % exe, env=env), flush=True)
    for (threads, batch, nnt) in [(64, 64, 1), (96, 48, 2), (128, 64, 2)]:
        cfgfile = W + '/probe.cfg'
        open(cfgfile, 'w').write(cfg_text(threads, batch, nnt, backend))
        ok, c, total, el, lp, tp, errs, errtail = run(exe, cfgfile)
        print('cfg threads=%d batch=%d nnthreads=%d: ok=%s %d/%d evals in %.1f s = %.0f evals/s; errors %d'
              % (threads, batch, nnt, ok, c, total, el, c / max(el, 1e-9), len(errs)), flush=True)
        if not ok:
            print('stderr tail:', errtail, errs[:2], flush=True)
            break
        m = np.isfinite(ref['logp'])
        d_ = np.abs(lp - ref['logp'])[m]
        print('  vs PC: mean |dlogp| %.4f, p95 %.4f, top1-flag agreement %.4f, mean logp ours %.4f pc %.4f'
              % (d_.mean(), np.percentile(d_, 95), (tp[m] == ref['top1'][m]).mean(), lp[m].mean(),
                 ref['logp'][m].mean()), flush=True)
        if best is None or c / el > best[0]:
            best = (c / el, cand, threads, batch, nnt)
    if best:
        break
print('BEST', best, flush=True)
