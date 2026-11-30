"""rank-026 diag5: (1) the A - stack slope on the last-move share with controls (stack level, size, colour, HD[1]
share), dev vs test, public and private halves separately, bootstrap SEs; (2) how many S018 answers an AGGRESSIVE
correction would change, in either direction. Nothing is written as a candidate.

    python -X utf8 diag5.py      (run from Task2_Project; CPU; reads DEV labels nowhere: only label-free statistics)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import evalkit as ek  # noqa: E402
import stacker  # noqa: E402

R, L = 8, np.arange(10)
rng = np.random.default_rng(0)
norm = lambda lp: np.asarray(lp, float) - np.logaddexp.reduce(np.asarray(lp, float), -1, keepdims=True)  # noqa: E731
ml = lambda lp: (np.exp(norm(lp)) * L).sum(-1)  # noqa: E731

# ------------------------------------------------------------------ data (as diag1)
d = ek.make_draws('dev', R=200)
n, pid = d['n'][:R], d['pid'][:R]
st_d = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R])
la_d = np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R]
tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'color', 'n_moves']).set_index('gid')
hd = ek.hd_table()
cov = {k: np.zeros(n.shape) for k in ('last', 'hd1', 'black')}
for r in range(R):
    g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
    t = tr.loc[g]
    s0 = np.concatenate([[0], np.cumsum(n[r])[:-1]])
    cov['last'][r] = np.add.reduceat(((t['n_moves'].to_numpy() % 2 == 1) == (t['color'].to_numpy() == 'B')).astype(float), s0) / n[r]
    cov['hd1'][r] = np.add.reduceat((hd.loc[g].to_numpy() == 1).astype(float), s0) / n[r]
    cov['black'][r] = np.add.reduceat((t['color'].to_numpy() == 'B').astype(float), s0) / n[r]
ts = np.load('data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz')
qid = ts['qid']
st_t = norm(ts['stack'])
za = np.load('data/oppid/all/LL_test_e2dp.npz')
la_t = za['LLa'][pd.Index(za['qid']).get_indexer(qid)]
te = pd.read_csv('data/test_games.csv')
te['last'] = ((te['n_moves'] % 2 == 1) == (te['color'] == 'B')).astype(float)
te['hd1'] = (te['hd'] == 1).astype(float)
te['black'] = (te['color'] == 'B').astype(float)
gq = te.groupby('question_id').agg(last=('last', 'mean'), hd1=('hd1', 'mean'), black=('black', 'mean'), n=('k', 'size')).reindex(qid)
pub = np.char.startswith(qid.astype(str), 'pub')
nt = gq['n'].to_numpy()

# S018 reproduction check
s018 = pd.read_csv('logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv').set_index('question_id')['pred_rank']
lev = {l: i for i, l in enumerate(ek.LEVELS)}
ans0 = ek.decode_expscore(st_t + la_t)
assert (ans0 == s018.reindex(qid).map(lev).to_numpy()).all(), 'stack + A does not reproduce S018'
print('S018 reproduced from stack + A: 800 / 800 answers')


def design(es, last, nn, black, hd1):
    return np.column_stack([np.ones(len(es)), last - 0.5, es - 4.5, (nn == 10), (nn == 15), (nn == 20), black, hd1]).astype(float)


NAMES = ['const', 'last-0.5', 'stack level', 'n=10', 'n=15', 'n=20', 'black', 'hd1']

# ------------------------------------------------------------------ (1) controlled regression
print('\n(1) A - stack (A spread >= 4) on (last share - 0.5) with controls: stack mean level, size factors, colour, HD[1] share')
Ed, Et = ml(la_d) - ml(st_d), ml(la_t) - ml(st_t)
md = (la_d.max(-1) - la_d.min(-1)) >= 4
mt = (la_t.max(-1) - la_t.min(-1)) >= 4
Xd = design(ml(st_d)[md], cov['last'][md], n[md], cov['black'][md], cov['hd1'][md])
bd = np.linalg.lstsq(Xd, Ed[md], rcond=None)[0]
players = np.unique(pid)
pi = np.searchsorted(players, pid)[md]
bs = []
for _ in range(500):
    w = np.bincount(rng.integers(0, len(players), len(players)), minlength=len(players))[pi].astype(float)
    sw = np.sqrt(w)
    bs.append(np.linalg.lstsq(Xd * sw[:, None], Ed[md] * sw, rcond=None)[0])
sed = np.std(bs, 0)
print('  dev  (%d questions, player bootstrap): ' % md.sum() + ' | '.join('%s %+.3f+-%.3f' % (k, b, s) for k, b, s in zip(NAMES[1:], bd[1:], sed[1:])))


def test_fit(mask, label):
    X = design(ml(st_t)[mask], gq['last'].to_numpy()[mask], nt[mask], gq['black'].to_numpy()[mask], gq['hd1'].to_numpy()[mask])
    y = Et[mask]
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    bb = []
    for _ in range(1000):
        ix = rng.integers(0, len(y), len(y))
        bb.append(np.linalg.lstsq(X[ix], y[ix], rcond=None)[0])
    se = np.std(bb, 0)
    print('  %-8s(%d questions, question bootstrap): ' % (label, mask.sum()) + ' | '.join('%s %+.3f+-%.3f' % (k, v, s) for k, v, s in zip(NAMES[1:], b[1:], se[1:])))
    return b, se


test_fit(mt, 'test')
test_fit(mt & pub, 'public')
test_fit(mt & ~pub, 'private')
# size-specific slopes (same controls)
print('  size-specific slope of A - stack on (last - 0.5), same controls (dev | test | public | private):')
for k in (5, 10, 15, 20):
    out = []
    for nm, E, m, X0 in (('dev', Ed, md & (n == k), None), ('test', Et, mt & (nt == k), None), ('pub', Et, mt & pub & (nt == k), None), ('priv', Et, mt & ~pub & (nt == k), None)):
        if nm == 'dev':
            X = design(ml(st_d)[m], cov['last'][m], n[m], cov['black'][m], cov['hd1'][m])[:, [0, 1, 2, 6, 7]]
        else:
            X = design(ml(st_t)[m], gq['last'].to_numpy()[m], nt[m], gq['black'].to_numpy()[m], gq['hd1'].to_numpy()[m])[:, [0, 1, 2, 6, 7]]
        y = E[m]
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        bb = [np.linalg.lstsq(X[ix], y[ix], rcond=None)[0][1] for ix in (rng.integers(0, len(y), len(y)) for _ in range(500))]
        out.append('%s %+.2f+-%.2f (q %d)' % (nm, b[1], np.std(bb), m.sum()))
    print('    n=%2d: %s' % (k, ' | '.join(out)))

# ------------------------------------------------------------------ (2) aggressive corrections: how many answers move?
print('\n(2) Aggressive corrections, counted against S018 (no file written)')
EDGES = ((0, 0.45), (0.45, 0.55), (0.55, 1.01))


def cell_of(nn, last):
    c = np.full(len(nn), -1)
    for i, k in enumerate((5, 10, 15, 20)):
        for j, (lo, hi) in enumerate(EDGES):
            c[(nn == k) & (last >= lo) & (last < hi)] = 3 * i + j
    return c


cd = cell_of(n.ravel(), cov['last'].ravel()).reshape(n.shape)
ct = cell_of(nt, gq['last'].to_numpy())
delta = np.zeros(800)
print('  cell excess = mean test (A - stack) - mean dev (A - stack), A spread >= 4:')
for c in range(12):
    a, b = md & (cd == c), mt & (ct == c)
    if b.sum() < 10 or a.sum() < 20:
        continue
    ex = Et[b].mean() - Ed[a].mean()
    delta[ct == c] = ex
    print('    n=%2d last %s: %+.3f (test q %d with A informative, %d in the cell)' % ((5, 10, 15, 20)[c // 3], EDGES[c % 3], ex, b.sum(), (ct == c).sum()))


def tilt(lp, target):
    """exponential tilt of each row so that its mean level equals target (bisection on tau)."""
    lp = norm(lp)
    lo, hi = np.full(len(lp), -8.0), np.full(len(lp), 8.0)
    for _ in range(60):
        mid = (lo + hi) / 2
        m = ml(lp + mid[:, None] * L)
        lo = np.where(m < target, mid, lo)
        hi = np.where(m >= target, mid, hi)
    return norm(lp + ((lo + hi) / 2)[:, None] * L)


lv = np.clip(ml(st_t) + delta, 0.05, 8.95)
st_h2 = tilt(st_t, lv)                                   # H2: the stack moves to A (A is right)
pa = norm(la_t)
la_h1 = tilt(pa, np.clip(ml(pa) - delta, 0.05, 8.95)) + (la_t - pa)   # H1: A moves to the stack (the stack is right)
for nm, lp in (('H2: stack shifted to A', st_h2 + la_t), ('H1: A shifted to the stack', st_t + la_h1),
               ('H2 at half size', tilt(st_t, np.clip(ml(st_t) + delta / 2, 0.05, 8.95)) + la_t)):
    a = ek.decode_expscore(lp)
    ch = a != ans0
    print('  %-28s changes %3d answers: public %3d, private %3d | by one level %d, by more %d | mean answer shift %+.3f' % (
        nm, ch.sum(), (ch & pub).sum(), (ch & ~pub).sum(), (np.abs(a - ans0) == 1).sum(), (np.abs(a - ans0) > 1).sum(), (a - ans0).mean()))
print('  scale: one changed public answer moves the public score by at most 1/400 = 0.0025 (exact <-> one level off: 0.0016)')
