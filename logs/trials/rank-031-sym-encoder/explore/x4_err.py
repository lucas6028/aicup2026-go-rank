"""Error anatomy of the C6 setup on CALIB (weights from r30_weights.json 'dev'): per level, confusion, by evidence."""
import os, sys, json
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, stacker, evalkit as ek
np.set_printoptions(linewidth=200, precision=3, suppress=True)
def lsm(x): return x - np.logaddexp.reduce(x, -1, keepdims=True)
d = stacker.calib_draws(R=200, seed=0); R8 = 8
lab, nq = d['label'][:R8], d['n'][:R8]
S = lsm(np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R8].astype(np.float64))
A = np.load(os.path.join(oppid.DATA, 'oppid', 'val', 'LL_calib_e2dp.npz'))['LLa'][:R8]
w = json.load(open(os.path.join(R, 'logs/trials/rank-030-prior-shift/r30_weights.json')))['dev']
z = w[0] * S + w[1] * A
ans = np.stack([ek.decode_expscore(z[r]) for r in range(R8)])
sc = np.stack([ek.per_question_score(ans[r], lab[r]) for r in range(R8)])
print('calib C6w score %.4f' % sc.mean(), 'exact %.3f' % (ans == lab).mean(), 'off-by-1 %.3f' % (np.abs(ans - lab) == 1).mean(), 'off>=2 %.3f' % (np.abs(ans - lab) >= 2).mean())
print('per true level score:', np.array([sc[lab == t].mean() for t in range(10)]))
print('per true level exact:', np.array([(ans == lab)[lab == t].mean() for t in range(10)]))
C = np.zeros((10, 10)); np.add.at(C, (lab.ravel(), ans.ravel()), 1)
print('confusion rows=true, cols=answer (per 100):'); print(np.round(100 * C / C.sum(1, keepdims=True), 0))
for name, x in (('stack', S), ('A', A)):
    a2 = np.stack([ek.decode_expscore(x[r]) for r in range(R8)]); s2 = np.stack([ek.per_question_score(a2[r], lab[r]) for r in range(R8)])
    print(name, 'alone %.4f' % s2.mean(), 'per level', np.array([s2[lab == t].mean() for t in range(10)]))
# evidence strength of A = spread of LLa
spread = A.max(-1) - A.min(-1)
for lo, hi in ((0, 2), (2, 4), (4, 8), (8, 16), (16, 1e9)):
    m = (spread >= lo) & (spread < hi)
    print('A spread [%g,%g): share %.3f score %.3f | n mean %.1f' % (lo, hi, m.mean(), sc[m].mean(), nq[m].mean()))
# oracle: if posterior were perfect, what would expected score be? self-estimate
p = np.exp(lsm(z));
G = np.exp(-np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]).astype(float)); G[np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]) > 1] = 0
self_est = (p @ G).max(-1)
print('self-estimated score %.4f (true %.4f)' % (self_est.mean(), sc.mean()))
for k in (5, 10, 15, 20):
    m = nq == k
    print(' n=%d score %.3f self %.3f exact %.3f' % (k, sc[m].mean(), self_est[m].mean(), (ans == lab)[m].mean()))
# mean signed error by level
print('mean signed error (answer - true) per level', np.array([(ans - lab)[lab == t].mean() for t in range(10)]))
