"""Step 17 (label-free): is the lower recognition rate on test tied to HD[1] games or to board orientation?

rank-010 found that black's first move lies in an unusual quadrant 2-4x more often on test, mostly in HD[1] games.
The identity matcher keeps the board orientation on purpose (it is a personal habit), so games stored in another
orientation would not be recognised. Share of opponent sides with top p > 0.5, by HD and by the quadrant of
black's first move, for calib / dev / test, with the J3 parameters.
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

OUT = os.path.join(oppid.DATA, 'oppid')
Pj = json.load(open(os.path.join(HERE, 's5_params_ens_sim_nbq.json')))
g, mv = oppid.load_train()
tg, tmv = oppid.load_test()
N = len(g)
first_tr = np.asarray(mv)[g['start'].to_numpy()]
first_te = np.asarray(tmv)[tg['start'].to_numpy()]


def quad(p):
    y, x = np.divmod(p, 19)
    return np.where((x == 9) | (y == 9), 'centre', np.where(y < 9, np.where(x > 9, 'upper-right', 'upper-left'), np.where(x > 9, 'lower-right', 'lower-left')))


def ptop(lab):
    lg = Pj['a'] * lab['val'][:, :12].astype(np.float64)
    mx = np.maximum(lg.max(1), Pj['c0'])
    e = np.exp(lg - mx[:, None])
    return e[:, 0] / (e.sum(1) + np.exp(Pj['c0'] - mx))


sets = {}
for name, f in (('calib', 'ens_sim_lab_calib.npz'), ('dev', 'ens_sim_lab_dev.npz'), ('test', 'ens_simtest_lab_test.npz')):
    lab = np.load(os.path.join(OUT, f))
    r = lab['rows']
    if name == 'test':
        t = tg.iloc[r - N]
        df = pd.DataFrame(dict(hd=t['hd'].to_numpy(), tb=(t['color'] == 'B').to_numpy(), q=quad(first_te[r - N]), n=t['n_moves'].to_numpy()))
    else:
        t = g.iloc[r]
        df = pd.DataFrame(dict(hd=t['hd'].to_numpy(), tb=(t['color'] == 'B').to_numpy(), q=quad(first_tr[r]), n=t['n_moves'].to_numpy()))
    df['rec'] = ptop(lab) > 0.5
    sets[name] = df
print('share of opponent sides recognised (top p > 0.5)   [n games]')
print('by HD:')
for hdv in (0, 1):
    print(f'  HD{hdv}: ' + '   '.join(f'{k} {d[d.hd == hdv].rec.mean():.3f} [{(d.hd == hdv).sum()}]' for k, d in sets.items()))
print('by HD x target colour:')
for hdv in (0, 1):
    for tb in (True, False):
        print(f'  HD{hdv} target {"black" if tb else "white"}: ' + '   '.join(f'{k} {d[(d.hd == hdv) & (d.tb == tb)].rec.mean():.3f} [{((d.hd == hdv) & (d.tb == tb)).sum()}]' for k, d in sets.items()))
print("by quadrant of black's first move:")
for qv in ('upper-right', 'lower-right', 'upper-left', 'lower-left', 'centre'):
    print(f'  {qv:12s}: ' + '   '.join(f'{k} {d[d.q == qv].rec.mean():.3f} [{(d.q == qv).sum()}, share {np.mean(d.q == qv):.3f}]' for k, d in sets.items()))
print('quadrant shares within HD1:')
for qv in ('upper-right', 'lower-right', 'upper-left', 'lower-left'):
    print(f'  {qv:12s}: ' + '   '.join(f'{k} {np.mean(d[d.hd == 1].q == qv):.3f}' for k, d in sets.items()))
print('HD1 share: ' + '   '.join(f'{k} {np.mean(d.hd == 1):.3f}' for k, d in sets.items()))
