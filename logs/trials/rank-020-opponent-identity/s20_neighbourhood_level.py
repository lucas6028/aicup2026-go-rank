"""Step 20 (gallery labels only): does a recognised opponent's NEIGHBOURHOOD say more about the target's level
than the opponent's own label?

A recognised opponent X gives the target's level through the pairing table rho(target level | X's label): the
target's level equals X's label in ~45% of cases. If players are paired by actual strength and labels are a noisy
reading of it, then the labels of the players X meets (X's recognised opponents, and the labelled players who met
X) measure X's strength better than X's own label does, and should predict a new opponent's label better.

Edges: pool-B sides (opponent side of a gallery game) whose top labelled candidate has p > PMIN under the J3
softmax. For an edge (G = game target, X = recognised opponent): m_X = mean label of X's other neighbours
(every edge that touches X in either role, the pair (G, X) itself left out).
Reports how well L_G is predicted by L_X, by m_X, and by both (linear fit on half the players, scored on the rest).
"""
import sys, os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

OUT = os.path.join(oppid.DATA, 'oppid')
PMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
Pj = json.load(open(os.path.join(HERE, 's5_params_ens_sim_nbq.json')))
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
y = g['y'].to_numpy(); hd = g['hd'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
lab = dict(np.load(os.path.join(OUT, 'ens_sim_lab_poolB.npz')))
rows, idx, val = lab['rows'], lab['idx'], lab['val'].astype(np.float64)
lg = Pj['a'] * val
mx = np.maximum(lg.max(1), Pj['c0'])
e = np.exp(lg - mx[:, None])
p1 = e[:, 0] / (e.sum(1) + np.exp(Pj['c0'] - mx))
m = p1 > PMIN
G, X, w, h = pid[rows[m]], idx[m, 0], p1[m], hd[rows[m]]
print(f'edges with p > {PMIN}: {m.sum()} of {len(rows)} pool-B sides ({m.mean():.3f}); distinct targets {len(np.unique(G))}, distinct recognised opponents {len(np.unique(X))}')
LG, LX = plevel[G], plevel[X]
print(f'all edges: L_X == L_G {np.mean(LX == LG):.3f}, within 1 {np.mean(np.abs(LX - LG) <= 1):.3f}, SD of L_X - L_G {np.std(LX - LG):.3f}, mean {np.mean(LX - LG):+.3f}')
# neighbourhood sums per player over all edges, both roles (a player's neighbours = the other end of each edge)
P = len(players)
s_sum = np.bincount(X, weights=LG, minlength=P) + np.bincount(G, weights=LX, minlength=P)
s_cnt = np.bincount(X, minlength=P) + np.bincount(G, minlength=P)
# leave the pair (G, X) out: remove every edge between this G and this X (rematches) from X's sums
pair = G.astype(np.int64) * P + X
pair_r = X.astype(np.int64) * P + G                         # the same two players with roles swapped
up, inv = np.unique(np.concatenate([pair, pair_r]), return_inverse=True)
cnt_pair = np.bincount(inv, minlength=len(up))
n_gx = cnt_pair[inv[:len(pair)]] + np.where(np.isin(pair, pair_r), cnt_pair[np.searchsorted(up, pair_r).clip(0, len(up) - 1)] * (up[np.searchsorted(up, pair_r).clip(0, len(up) - 1)] == pair_r), 0) * 0
# simpler and exact enough: count edges between the two players in the stored role only, plus swapped-role edges
same = pd.Series(1, index=pd.MultiIndex.from_arrays([G, X])).groupby(level=[0, 1]).sum()
swapped = pd.Series(1, index=pd.MultiIndex.from_arrays([X, G])).groupby(level=[0, 1]).sum()
key = pd.MultiIndex.from_arrays([G, X])
n_same = same.reindex(key).to_numpy()
n_swap = swapped.reindex(key).fillna(0).to_numpy()
k = s_cnt[X] - n_same - n_swap                              # X's other neighbours
mX = (s_sum[X] - (n_same + n_swap) * LG) / np.maximum(k, 1)
ok = k >= 5
print(f'edges whose opponent has >= 5 other neighbours: {ok.mean():.3f} (median other neighbours {np.median(k[ok]):.0f})')
for name, mm in (('HD0', ok & (h == 0)), ('HD1', ok & (h == 1))):
    a, b, c = LG[mm].astype(float), LX[mm].astype(float), mX[mm]
    print(f'{name}: n {mm.sum()} | corr(L_G, L_X) {np.corrcoef(a, b)[0, 1]:.3f} | corr(L_G, m_X) {np.corrcoef(a, c)[0, 1]:.3f} | corr(L_X, m_X) {np.corrcoef(b, c)[0, 1]:.3f}'
          f' | RMSE of L_G from L_X {np.sqrt(np.mean((a - b) ** 2)):.3f}, from m_X {np.sqrt(np.mean((a - c) ** 2)):.3f} | exact: L_X {np.mean(a == b):.3f}, round(m_X) {np.mean(a == np.round(c)):.3f}')
    half = (np.random.default_rng(0).random(P) < 0.5)[G[mm]]
    A = np.column_stack([np.ones(mm.sum()), b, c])
    coef = np.linalg.lstsq(A[half], a[half], rcond=None)[0]
    pr = A[~half] @ coef
    print(f'     linear fit on half the targets: L_G ~ {coef[0]:+.2f} {coef[1]:+.3f} L_X {coef[2]:+.3f} m_X | held-out RMSE {np.sqrt(np.mean((a[~half] - pr) ** 2)):.3f} (L_X alone {np.sqrt(np.mean((a[~half] - b[~half]) ** 2)):.3f}) | exact after rounding {np.mean(a[~half] == np.round(pr)):.3f}, within 1 {np.mean(np.abs(a[~half] - np.round(pr)) <= 1):.3f}')
