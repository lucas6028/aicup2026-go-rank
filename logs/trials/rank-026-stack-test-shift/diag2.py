"""rank-026 diag2: off-equilibrium players. (a) Is the last-move share over-dispersed on test (players who win or lose
more than chance)? (b) On dev, with labels: for players whose WHOLE file shows a high or low last-move share, which
reading is closer to the label: the stack (how they play) or direction A (whom they are matched with)?

    python -X utf8 diag2.py            (run from Task2_Project; CPU; reads DEV labels only)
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


tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'player_id', 'color', 'n_moves'], dtype={'player_id': str})
tr['hd'] = ek.hd_table().reindex(tr['gid']).to_numpy()
tr['last'] = ((tr['n_moves'] % 2 == 1) == (tr['color'] == 'B')).astype(float)
te = pd.read_csv('data/test_games.csv')
te['last'] = ((te['n_moves'] % 2 == 1) == (te['color'] == 'B')).astype(float)

# ------------------------------------------------------------------ (a) over-dispersion of the question last-move share
d = ek.make_draws('dev', R=200)
lab, n, pid = d['label'][:R], d['n'][:R], d['pid'][:R]
gl = tr.set_index('gid')['last']
qlast = np.zeros(n.shape)
for r in range(R):
    g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
    qlast[r] = np.add.reduceat(gl.loc[g].to_numpy(), np.concatenate([[0], np.cumsum(n[r])[:-1]])) / n[r]
tq = te.groupby('question_id').agg(last=('last', 'mean'), n=('k', 'size'))
print('(a) last-move share of a question: observed variance / binomial variance p(1-p)/n (1.0 = every player at the same rate)')
for k in (5, 10, 15, 20):
    a = qlast[n == k]
    b = tq.loc[tq['n'] == k, 'last'].to_numpy()
    va = a.var() / (a.mean() * (1 - a.mean()) / k)
    vb = b.var() / (b.mean() * (1 - b.mean()) / k)
    # spread of the players' own rates implied by the excess variance
    sa = np.sqrt(max(a.var() - a.mean() * (1 - a.mean()) / k, 0))
    sb = np.sqrt(max(b.var() - b.mean() * (1 - b.mean()) / k, 0))
    print('  n=%2d  dev mean %.3f ratio %.2f (sd of player rates %.3f) | test mean %.3f ratio %.2f (sd %.3f) | test questions %d' % (
        k, a.mean(), va, sa, b.mean(), vb, sb, len(b)))
# the same for training players' whole files (HD<=1, >= 40 games): how spread are the true rates in training?
pf = tr[tr['hd'] <= 1].groupby('player_id')['last'].agg(['mean', 'size'])
pf = pf[pf['size'] >= 40]
exc = pf['mean'].var() - (pf['mean'] * (1 - pf['mean']) / pf['size']).mean()
print('  training players with >= 40 HD<=1 games: %d; sd of their whole-file last-move share %.3f, of which chance %.3f -> sd of true rates %.3f' % (
    len(pf), pf['mean'].std(), np.sqrt((pf['mean'] * (1 - pf['mean']) / pf['size']).mean()), np.sqrt(max(exc, 0))))

# ------------------------------------------------------------------ (b) dev: whole-file last-move share vs the two readings
st = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R])
la = np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R]
Es, Ea, Ec = mean_level(st), mean_level(la), mean_level(st + la)
spread = la.max(-1) - la.min(-1)
fs = pf.reindex(np.unique(pid))
wl = tr[tr['hd'] <= 1].groupby('player_id')['last'].agg(['mean', 'size']).reindex(pid.ravel())
w = wl['mean'].to_numpy().reshape(pid.shape)
ng = wl['size'].to_numpy().reshape(pid.shape)
players = np.unique(pid)
pi = np.searchsorted(players, pid)


def boot(x, m, B=300):
    s = np.bincount(pi[m], weights=x[m], minlength=len(players))
    c = np.bincount(pi[m], minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / np.maximum(c[ix].sum(1), 1)).std())


sc_s = ek.per_question_score(np.stack([ek.decode_expscore(st[r]) for r in range(R)]), lab)
sc_c = ek.per_question_score(np.stack([ek.decode_expscore(st[r] + la[r]) for r in range(R)]), lab)
print('\n(b) dev players by their whole-file last-move share (HD<=1 games, both colours; median %d games per player)' % np.median(ng))
print('    columns: questions | true - stack | true - A (A spread >= 4) | A - stack (spread >= 4) | score stack / stack x A')
for lo, hi in ((0, 0.44), (0.44, 0.48), (0.48, 0.52), (0.52, 0.56), (0.56, 1.01)):
    m = (w >= lo) & (w < hi)
    ma = m & (spread >= 4)
    print('  [%.2f,%.2f) q %4d (%3d players) | %+.3f +- %.3f | %+.3f +- %.3f | %+.3f +- %.3f | %.3f / %.3f' % (
        lo, hi, m.sum(), len(np.unique(pid[m])), (lab - Es)[m].mean(), boot(lab - Es, m), (lab - Ea)[ma].mean(), boot(lab - Ea, ma),
        (Ea - Es)[ma].mean(), boot(Ea - Es, ma), sc_s[m].mean(), sc_c[m].mean()))
wc = w - 0.5
for nm, y, m in (('true - stack', lab - Es, np.ones_like(w, bool)), ('true - A', lab - Ea, spread >= 4), ('A - stack', Ea - Es, spread >= 4),
                 ('true - stack x A', lab - Ec, np.ones_like(w, bool))):
    X = np.column_stack([np.ones(m.sum()), wc[m]])
    b = np.linalg.lstsq(X, y[m], rcond=None)[0]
    bs = []
    for _ in range(200):
        pick = np.bincount(rng.integers(0, len(players), len(players)), minlength=len(players))[pi[m]].astype(float)
        sw = np.sqrt(pick)
        bs.append(np.linalg.lstsq(X * sw[:, None], y[m] * sw, rcond=None)[0][1])
    print('  slope of %-16s on (whole-file share - 0.5): %+.2f +- %.2f levels per unit share' % (nm, b[1], np.std(bs)))
print('  sd of whole-file share over dev players %.3f' % pd.Series(w.ravel()).groupby(pid.ravel()).first().std())
