"""rank-027 b: is direction A biased by the question player's win share on a LABELLED set outside the fit (calib),
as the training analogue of rank-026 diag6 suggests (H1)? Calib: validation-gallery A (LL_calib_e2dp), the stack fitted
on dev only; dev for comparison. Controls: stack mean level, size factors, colour, HD[1] share. Player bootstrap.

    python -X utf8 logs/trials/rank-027-stack-colour/a_winshare_calib.py     (run from Task2_Project; CPU)
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import evalkit as ek, stacker  # noqa: E402
R, L = 8, np.arange(10)
rng = np.random.default_rng(0)
norm = lambda lp: np.asarray(lp, float) - np.logaddexp.reduce(np.asarray(lp, float), -1, keepdims=True)  # noqa: E731
ml = lambda lp: (np.exp(norm(lp)) * L).sum(-1)  # noqa: E731
tr = pd.read_csv('data/train_games.csv', usecols=['gid', 'player_id', 'color', 'n_moves'], dtype={'player_id': str}).set_index('gid')
tr['last'] = ((tr['n_moves'] % 2 == 1) == (tr['color'] == 'B')).astype(float)
hd = ek.hd_table()
tr['hd'] = hd.reindex(tr.index).to_numpy()
whole = tr[tr['hd'] <= 1].groupby('player_id')['last'].mean()


def covs(d):
    n = d['n'][:R]
    out = {k: np.zeros(n.shape) for k in ('last', 'hd1', 'black')}
    for r in range(R):
        g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
        s0 = np.concatenate([[0], np.cumsum(n[r])[:-1]])
        out['last'][r] = np.add.reduceat(tr.loc[g, 'last'].to_numpy(), s0) / n[r]
        out['hd1'][r] = np.add.reduceat((tr.loc[g, 'hd'].to_numpy() == 1).astype(float), s0) / n[r]
        out['black'][r] = np.add.reduceat((tr.loc[g, 'color'].to_numpy() == 'B').astype(float), s0) / n[r]
    return out


def fitb(y, X, pid):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    pl = np.unique(pid); pi = np.searchsorted(pl, pid)
    bs = []
    for _ in range(400):
        w = np.bincount(rng.integers(0, len(pl), len(pl)), minlength=len(pl))[pi].astype(float); sw = np.sqrt(w)
        bs.append(np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0])
    return b, np.std(bs, 0)


sets = {}
d = ek.make_draws('dev', R=200)
sets['dev'] = (d, norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:R]),
               np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R])
dc = stacker.calib_draws(R=200, seed=0)
sets['calib'] = (dc, norm(np.load('data/oppid/stack_dev2calib.npz')['logp'][:R]), np.load('data/oppid/val/LL_calib_e2dp.npz')['LLa'][:R])
for nm, (dd, st, la) in sets.items():
    c = covs(dd); lab, n, pid = dd['label'][:R], dd['n'][:R], dd['pid'][:R]
    m = (la.max(-1) - la.min(-1)) >= 4
    wf = whole.reindex(pid.ravel()).to_numpy().reshape(pid.shape)
    print('%s: %d questions with A spread >= 4 (of %d); question win share sd %.3f, whole-file sd %.3f' % (nm, m.sum(), m.size, c['last'][m].std(), np.nanstd(wf[m])))
    for wname, w in (('question share', c['last']), ('whole-file share', wf)):
        X = np.column_stack([np.ones(m.sum()), w[m] - 0.5, ml(st)[m] - 4.5, n[m] == 10, n[m] == 15, n[m] == 20, c['black'][m], c['hd1'][m]]).astype(float)
        for yname, y in (('true - A', lab - ml(la)), ('true - stack', lab - ml(st)), ('A - stack', ml(la) - ml(st))):
            b, se = fitb(y[m], X, pid[m])
            print('  %-16s %-13s slope %+.3f +- %.3f levels per unit share' % (wname, yname, b[1], se[1]))
