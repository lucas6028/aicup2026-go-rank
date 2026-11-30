"""rank-026 diag1: does the frozen L1 stack read test players differently from dev players?

    python -X utf8 diag1.py            (run from Task2_Project; CPU; reads DEV labels, never test or holdout labels)

Nothing is fitted on test. Every test number is label-free. Dev: draws 0-7 (the same 8 x 380 questions as every
rank-024 dev read), stack = stage-F out-of-fold, A = direction A of S018's setup on the leave-dev-out gallery
(LL_dev_e2dp.npz). Test: S018's stack (frozen L1) and A (LL_test_e2dp.npz, all-players gallery).

Per question covariates (the same definition on both sides): share of games in which the question player made the
last move (black first, strictly alternating: black moved last iff n_moves is odd), HD[1] share, mean game length,
colour, size n. Level index 0..9 = D..6D.
"""
import os
import sys

import numpy as np
import pandas as pd

T2 = os.getcwd()
sys.path.insert(0, os.path.join(T2, 'src'))
import evalkit as ek  # noqa: E402
import stacker  # noqa: E402

R = 8
L = np.arange(10)
rng = np.random.default_rng(0)


def norm(lp):
    lp = np.asarray(lp, np.float64)
    return lp - np.logaddexp.reduce(lp, -1, keepdims=True)


def mean_level(lp):
    return (np.exp(norm(lp)) * L).sum(-1)


# ------------------------------------------------------------------ dev
d = ek.make_draws('dev', R=200)
lab, n, pid = d['label'][:R], d['n'][:R], d['pid'][:R]
st_dev = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R])
la_dev = np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R]
tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'color', 'n_moves', 'alternating', 'black_first']).set_index('gid')
hd = ek.hd_table()
cov_dev = {k: np.zeros((R, n.shape[1])) for k in ('last', 'hd1', 'len', 'black')}
for r in range(R):
    g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
    t = tr.loc[g]
    last = ((t['n_moves'].to_numpy() % 2 == 1) == (t['color'].to_numpy() == 'B')).astype(float)
    starts = np.concatenate([[0], np.cumsum(n[r])[:-1]])
    nn = n[r].astype(float)
    cov_dev['last'][r] = np.add.reduceat(last, starts) / nn
    cov_dev['hd1'][r] = np.add.reduceat((hd.loc[g].to_numpy() == 1).astype(float), starts) / nn
    cov_dev['len'][r] = np.add.reduceat(t['n_moves'].to_numpy().astype(float), starts) / nn
    cov_dev['black'][r] = np.add.reduceat((t['color'].to_numpy() == 'B').astype(float), starts) / nn
    assert np.isin(cov_dev['black'][r], (0.0, 1.0)).all(), 'a dev question mixes colours'
alt_dev = tr.loc[d['gids'][d['goff'][0]:d['goff'][R]], 'alternating'].mean()

# ------------------------------------------------------------------ test
ts = np.load('data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz')
qid = ts['qid']
st_te = norm(ts['stack'])
za = np.load('data/oppid/all/LL_test_e2dp.npz')
ix = pd.Index(za['qid']).get_indexer(qid)
assert (ix >= 0).all() and len(set(ix)) == 800
la_te = za['LLa'][ix]
te = pd.read_csv('data/test_games.csv')
te['last'] = ((te['n_moves'] % 2 == 1) == (te['color'] == 'B')).astype(float)
te['hd1'] = (te['hd'] == 1).astype(float)
te['black'] = (te['color'] == 'B').astype(float)
gq = te.groupby('question_id').agg(last=('last', 'mean'), hd1=('hd1', 'mean'), len=('n_moves', 'mean'), black=('black', 'mean'),
                                   n=('k', 'size'), alt=('alternating', 'mean')).reindex(qid)
assert gq['n'].notna().all() and np.isin(gq['black'], (0.0, 1.0)).all()
cov_te = {k: gq[k].to_numpy() for k in ('last', 'hd1', 'len', 'black')}
n_te = gq['n'].to_numpy()
pub = np.char.startswith(qid.astype(str), 'pub')

print('alternating share of the games: dev %.4f, test %.4f' % (alt_dev, gq['alt'].mean()))

# ------------------------------------------------------------------ 1. covariates, dev vs test (questions as units)
print('\n1. Question covariates, dev (8 draws x 380) vs test (800): mean, and difference in test SEs')
for k in ('last', 'hd1', 'len', 'black'):
    a, b = cov_dev[k].ravel(), cov_te[k]
    print('  %-6s dev %.4f  test %.4f (public %.4f, private %.4f)  diff %+.4f = %+.1f SE' % (
        k, a.mean(), b.mean(), b[pub].mean(), b[~pub].mean(), b.mean() - a.mean(), (b.mean() - a.mean()) / (b.std() / np.sqrt(len(b)))))
print('  last-move share by size (dev / test):', ' '.join('n=%d %.3f/%.3f' % (k, cov_dev['last'][n == k].mean(), cov_te['last'][n_te == k].mean()) for k in (5, 10, 15, 20)))

# ------------------------------------------------------------------ 2. dev with labels: stack residual vs covariates
Es_dev, Ea_dev, Ec_dev = mean_level(st_dev), mean_level(la_dev), mean_level(st_dev + la_dev)
players = np.unique(pid)
pi = np.searchsorted(players, pid)


def boot_mean(x, mask=None, B=400):
    """player-bootstrap SE of the mean of x over the masked dev questions."""
    m = np.ones_like(x, bool) if mask is None else mask
    s = np.bincount(pi[m], weights=x[m], minlength=len(players))
    c = np.bincount(pi[m], minlength=len(players)).astype(float)
    ixb = rng.integers(0, len(players), (B, len(players)))
    return float((s[ixb].sum(1) / np.maximum(c[ixb].sum(1), 1)).std())


def ols(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    return np.linalg.lstsq(X, y, rcond=None)[0]


print('\n2. Dev (labels): residual = true level - mean level read by the stack (and by stack x A)')
res_s, res_c = lab - Es_dev, lab - Ec_dev
sc_s = ek.per_question_score(np.stack([ek.decode_expscore(st_dev[r]) for r in range(R)]), lab)
sc_c = ek.per_question_score(np.stack([ek.decode_expscore(st_dev[r] + la_dev[r]) for r in range(R)]), lab)
print('  overall residual: stack %+.3f +- %.3f, stack x A %+.3f +- %.3f (levels)' % (res_s.mean(), boot_mean(res_s), res_c.mean(), boot_mean(res_c)))
for k, edges in (('last', [0, 0.4, 0.5, 0.6, 1.01]), ('hd1', [0, 1e-9, 0.25, 1.01]), ('len', [0, 180, 230, 280, 1e9])):
    x = cov_dev[k]
    cells = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (x >= lo) & (x < hi)
        if m.sum() < 30:
            continue
        cells.append('[%g,%g) q=%d res %+.3f+-%.3f / %+.3f, score %.3f / %.3f' % (
            lo, hi, m.sum(), res_s[m].mean(), boot_mean(res_s, m), res_c[m].mean(), sc_s[m].mean(), sc_c[m].mean()))
    print('  by %s (stack / stack x A):' % k)
    for c in cells:
        print('     ', c)
# slope of the residual on the covariates (pooled, standardised by the dev sd), with player-bootstrap SEs
Xn = [(cov_dev[k].ravel() - cov_dev[k].mean()) / cov_dev[k].std() for k in ('last', 'hd1', 'len', 'black')] + [np.log(n.ravel())]
for name, y in (('stack', res_s.ravel()), ('stack x A', res_c.ravel())):
    b = ols(y, Xn)
    bs = []
    pif = pi.ravel()
    for _ in range(200):
        pick = rng.integers(0, len(players), len(players))
        w = np.bincount(pick, minlength=len(players))[pif].astype(float)
        sw = np.sqrt(w)
        X = np.column_stack([np.ones(len(y))] + Xn)
        bs.append(np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0])
    se = np.std(bs, 0)
    print('  residual (%s) per 1 dev-sd of: last %+.3f+-%.3f | hd1 %+.3f+-%.3f | len %+.3f+-%.3f | black %+.3f+-%.3f | per log n %+.3f+-%.3f' % (
        (name,) + tuple(v for pair in zip(b[1:], se[1:]) for v in pair)))
# calibration slope: true level on the stack's mean level
b = ols(lab.ravel(), [Es_dev.ravel()])
print('  calibration: true = %.3f + %.3f x stack mean level (1.0 = calibrated in the mean)' % (b[0], b[1]))

# ------------------------------------------------------------------ 3. label-free parity: A against the stack
print('\n3. Label-free: mean level from direction A alone (flat prior) minus the stack\'s, on questions where A is informative')
spread_dev = la_dev.max(-1) - la_dev.min(-1)
spread_te = la_te.max(-1) - la_te.min(-1)
Es_te, Ea_te = mean_level(st_te), mean_level(la_te)
print('  A spread (nats) quantiles 50/75/90: dev %s, test %s' % (np.round(np.quantile(spread_dev, [.5, .75, .9]), 2), np.round(np.quantile(spread_te, [.5, .75, .9]), 2)))
for thr in (2.0, 4.0, 8.0):
    md, mt = spread_dev >= thr, spread_te >= thr
    dd, dt = (Ea_dev - Es_dev)[md], (Ea_te - Es_te)[mt]
    # on dev, the same quantity against the truth tells what "A - stack" means when the stack is right on average
    print('  spread >= %.0f: share dev %.3f test %.3f | A - stack: dev %+.3f +- %.3f, test %+.3f +- %.3f (public %+.3f, private %+.3f) | dev: A - true %+.3f, stack - true %+.3f' % (
        thr, md.mean(), mt.mean(), dd.mean(), boot_mean(Ea_dev - Es_dev, md), dt.mean(), dt.std() / np.sqrt(len(dt)),
        (Ea_te - Es_te)[mt & pub].mean(), (Ea_te - Es_te)[mt & ~pub].mean(), (Ea_dev - lab)[md].mean(), (Es_dev - lab)[md].mean()))
thr = 4.0
md, mt = spread_dev >= thr, spread_te >= thr
print('  spread >= 4, by covariate bin (A - stack, dev / test):')
for k, edges in (('last', [0, 0.4, 0.5, 0.6, 1.01]), ('hd1', [0, 1e-9, 0.25, 1.01]), ('stack level', [0, 2, 4, 6, 8, 10])):
    xd = cov_dev[k] if k != 'stack level' else Es_dev
    xt = cov_te[k] if k != 'stack level' else Es_te
    row = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a = md & (xd >= lo) & (xd < hi)
        c = mt & (xt >= lo) & (xt < hi)
        if a.sum() < 20 or c.sum() < 10:
            continue
        row.append('[%g,%g) %+.3f (q %d) / %+.3f +- %.3f (q %d)' % (lo, hi, (Ea_dev - Es_dev)[a].mean(), a.sum(),
                                                               (Ea_te - Es_te)[c].mean(), (Ea_te - Es_te)[c].std() / np.sqrt(c.sum()), c.sum()))
    print('    %-11s' % k, ' | '.join(row))
# slope of A on the stack (how much A follows the stack), dev vs test
for nm, ea, es, m in (('dev', Ea_dev, Es_dev, md), ('test', Ea_te, Es_te, mt)):
    b = ols(ea[m], [es[m]])
    print('  %s: A mean level = %.3f + %.3f x stack mean level (spread >= 4); corr %.3f' % (nm, b[0], b[1], np.corrcoef(ea[m], es[m])[0, 1]))

# ------------------------------------------------------------------ 4. the stack's own confidence and reading, dev vs test
print('\n4. The stack\'s reading, dev vs test (label-free on test)')
for nm, st, nq in (('dev', st_dev, n), ('test', st_te, n_te)):
    p = np.exp(st)
    ent = -(p * st).sum(-1)
    es = ek.expected_score_matrix(st)
    self_est = es.reshape(-1, 10).max(-1).mean()
    print('  %-4s mean level %.3f (sd %.3f) | entropy %.3f | top p %.3f | self-estimated score %.4f | by n:' % (
        nm, mean_level(st).mean(), mean_level(st).std(), ent.mean(), p.max(-1).mean(), self_est),
        ' '.join('%d: %.3f' % (k, es.reshape(-1, 10).max(-1)[nq.ravel() == k].mean()) for k in (5, 10, 15, 20)))
sc = ek.per_question_score(np.stack([ek.decode_expscore(st_dev[r]) for r in range(R)]), lab)
print('  dev true score of the stack alone %.4f; by n:' % sc.mean(), ' '.join('%d: %.3f' % (k, sc[n == k].mean()) for k in (5, 10, 15, 20)))
print('  stack argmax answers per level: dev %s | test %s' % (np.bincount(st_dev.argmax(-1).ravel(), minlength=10).tolist(), np.bincount(st_te.argmax(-1), minlength=10).tolist()))
