"""Pairing structure from confident pool-B recognitions (all-players gallery, S018 products). Training labels only."""
import os, sys, json
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'
import idpipe
np.set_printoptions(linewidth=220, precision=3, suppress=True)
P, PB = idpipe._load_params()
rho = P['rho']
print('rho shape', rho.shape)
for c in range(3):
    print('cond', c, '(0 HD0, 1 HD1 owner black, 2 HD1 owner white): rho[c, t(owner), level(opp)] row-normalised x100')
    print(np.round(100 * rho[c] / rho[c].sum(1, keepdims=True), 0))
X = idpipe.Ctx('all')
labB = X.load('ens_lab_poolB.npz')
p, pn = idpipe.lab_probs(labB['idx'][:, :12], labB['val'][:, :12], PB['a'], PB['c0'])
rows = labB['rows']
for thr in (0.8, 0.95, 0.99):
    k = p[:, 0] >= thr
    own = X.y[rows[k]]; opp = X.plevel[labB['idx'][k, 0]]; c = X.cond[rows[k]]
    print('\nconfident sides p >= %.2f: %d' % (thr, k.sum()))
    for cc in range(3):
        m = c == cc
        dlt = opp[m] - own[m]
        h = np.array([(dlt == x).mean() for x in range(-4, 5)])
        print('  cond %d n=%6d  P(opp - own = -4..4): %s  mean %+.3f' % (cc, m.sum(), np.round(h, 3), dlt.mean()))
    # by owner level, cond 0
    m = c == 0
    T = np.zeros((10, 10)); np.add.at(T, (own[m], opp[m]), 1)
    print('  cond 0 table rows=owner level, cols=recognised opp level (x100 row-norm):'); print(np.round(100 * T / T.sum(1, keepdims=True), 0))
    for cc in (1, 2):
        m = c == cc
        T = np.zeros((10, 10)); np.add.at(T, (own[m], opp[m]), 1)
        print('  cond %d table:' % cc); print(np.round(100 * T / np.maximum(T.sum(1, keepdims=True), 1), 0))
# HD share by level
g = X.g
print('\nHD1 share by owner level and colour (B, W):')
for t in range(10):
    m = (X.y == t) & (X.hd <= 1)
    print(t, round(float((X.hd[m & X.is_b] == 1).mean()), 3), round(float((X.hd[m & ~X.is_b] == 1).mean()), 3), ' hd>=2 share', round(float((X.hd[X.y == t] >= 2).mean()), 3))
