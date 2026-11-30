"""Step 12 (descriptive): when an opponent is confidently recognised, how far is that player's level from the target's?

    s12_mechanism.py <lab file prefix, e.g. ens_ep1_sim> <params name> [set=calib]
Reads calib labels (or the labels of the chosen set) for description only; nothing is fitted.
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

PREFIX, NAME = sys.argv[1], sys.argv[2]
SET = sys.argv[3] if len(sys.argv) > 3 else 'calib'
assert SET in ('calib',), 'descriptive check on calib only (dev is read once, by s5 dev)'
OUT = os.path.join(oppid.DATA, 'oppid')
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
y = g['y'].to_numpy(); hd = g['hd'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
Pj = json.load(open(os.path.join(HERE, f's5_params_{NAME}.json')))
z = np.load(os.path.join(OUT, f'{PREFIX}_lab_{SET}.npz'))
rows, idx, val = z['rows'], z['idx'][:, :12], z['val'][:, :12].astype(np.float64)
lg = Pj['a'] * val
mx = np.maximum(lg.max(1), Pj['c0'])
e = np.exp(lg - mx[:, None]); Z = e.sum(1) + np.exp(Pj['c0'] - mx)
p1 = e[:, 0] / Z
d = plevel[idx[:, 0]] - y[rows]
print(f'{SET}: {len(rows)} opponent sides, {g.loc[rows, "player_id"].nunique()} players; parameters {NAME}')
print('top-candidate probability | share of sides | recognised level - target level:  exact  within 1   mean   | HD0 exact / HD1 exact')
for lo, hi in ((0.0, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.01)):
    m = (p1 >= lo) & (p1 < hi)
    if m.sum() < 5:
        continue
    h0, h1 = m & (hd[rows] == 0), m & (hd[rows] == 1)
    print(f'   [{lo:.2f}, {hi:.2f})              {m.mean():.3f}                                     {np.mean(d[m] == 0):.3f}   {np.mean(np.abs(d[m]) <= 1):.3f}   {d[m].mean():+.2f}   | {np.mean(d[h0] == 0):.3f} / {np.mean(d[h1] == 0) if h1.sum() else float("nan"):.3f}')
per_q = pd.Series((p1 > 0.5).astype(float)).groupby(g.loc[rows, 'player_id'].to_numpy()).mean()
print(f'share of a player\'s pool games with a recognised opponent (p > 0.5): mean {per_q.mean():.3f}, players with none {np.mean(per_q == 0):.3f}')
print('chance level of "exact" for a random gallery player: %.3f, "within 1": %.3f' % (
    np.mean(plevel[np.unique(idx)][None, :] == y[rows][:2000, None]), np.mean(np.abs(plevel[np.unique(idx)][None, :] - y[rows][:2000, None]) <= 1)))
