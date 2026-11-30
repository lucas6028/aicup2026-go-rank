"""rank-026 diag3: A - stack by last-move share WITHIN each question size, dev vs test (label-free on test), and the
same for the combined reading (stack x A) against the stack. Run from Task2_Project."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import evalkit as ek, stacker  # noqa: E402
R = 8; L = np.arange(10)
norm = lambda lp: lp - np.logaddexp.reduce(lp, -1, keepdims=True)
ml = lambda lp: (np.exp(norm(np.asarray(lp, float))) * L).sum(-1)
d = ek.make_draws('dev', R=200); lab, n = d['label'][:R], d['n'][:R]
st = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R])
la = np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R]
tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'color', 'n_moves']).set_index('gid')
last = ((tr['n_moves'] % 2 == 1) == (tr['color'] == 'B')).astype(float)
ql = np.zeros(n.shape)
for r in range(R):
    g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
    ql[r] = np.add.reduceat(last.loc[g].to_numpy(), np.concatenate([[0], np.cumsum(n[r])[:-1]])) / n[r]
ts = np.load('data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz'); qid = ts['qid']; stt = norm(ts['stack'])
za = np.load('data/oppid/all/LL_test_e2dp.npz'); lat = za['LLa'][pd.Index(za['qid']).get_indexer(qid)]
te = pd.read_csv('data/test_games.csv'); te['last'] = ((te['n_moves'] % 2 == 1) == (te['color'] == 'B')).astype(float)
g = te.groupby('question_id').agg(last=('last', 'mean'), n=('k', 'size')).reindex(qid)
qlt, nt = g['last'].to_numpy(), g['n'].to_numpy()
Ed, Et = ml(la) - ml(st), ml(lat) - ml(stt)
Cd, Ct = ml(st + la) - ml(st), ml(stt + lat) - ml(stt)
sd, stp = la.max(-1) - la.min(-1), lat.max(-1) - lat.min(-1)
print('A - stack (A spread >= 4) and stack x A - stack (all questions), by size and last-move share; dev | test')
for k in (5, 10, 15, 20):
    row = []
    for lo, hi in ((0, 0.45), (0.45, 0.55), (0.55, 1.01)):
        a = (n == k) & (ql >= lo) & (ql < hi); b = (nt == k) & (qlt >= lo) & (qlt < hi)
        aa, bb = a & (sd >= 4), b & (stp >= 4)
        row.append('[%.2f,%.2f) A-s %+.2f | %+.2f+-%.2f (q %d)  comb-s %+.2f | %+.2f' % (lo, hi, Ed[aa].mean(), Et[bb].mean(),
                   Et[bb].std() / np.sqrt(max(bb.sum(), 1)), b.sum(), Cd[a].mean(), Ct[b].mean()))
    print('  n=%2d  ' % k + '   ||   '.join(row))
# pooled slope of (A - stack) on (last - 0.5) inside each size, dev vs test
for nm, E, q, nn, sp in (('dev', Ed, ql, n, sd), ('test', Et, qlt, nt, stp)):
    m = sp >= 4
    X = np.column_stack([np.ones(m.sum()), q[m] - 0.5] + [(nn[m] == k).astype(float) for k in (10, 15, 20)])
    b, res, *_ = np.linalg.lstsq(X, E[m], rcond=None)
    s2 = ((E[m] - X @ b) ** 2).sum() / (m.sum() - X.shape[1]); se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
    print('  %s: slope of A - stack on (last share - 0.5), sizes as factors: %+.2f +- %.2f levels per unit share (naive SE; dev questions repeat players)' % (nm, b[1], se))
