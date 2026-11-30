"""Do the same two players meet repeatedly? Measured on the opponent-side top candidates that rank-020 saved
for all 1,000,000 training games (all-players gallery, encoder + NB). Read-only on Task2_Project/data.
Usage: python -I -X utf8 pairs.py <Task2_Project dir> <out_json>
"""
import sys, json
import numpy as np, pandas as pd

root, out_json = sys.argv[1], sys.argv[2]
rng = np.random.default_rng(0)
z = np.load(f'{root}/data/oppid/ens_final_lab_poolB.npz')
rows, idx, val = z['rows'], z['idx'], z['val']
assert (rows == np.arange(len(rows))).all()
g = pd.read_csv(f'{root}/data/train_games.csv', usecols=['gid', 'player_id', 'level', 'color'])
hd = pd.read_csv(f'{root}/data/train_hd.csv')
assert (g.gid.values == np.arange(len(g))).all() and (hd.gid.values == g.gid.values).all()
LV = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
lvl = g.level.map({l: i for i, l in enumerate(LV)}).values
owner, players = g['player_id'].factorize()          # the player index rank-020 uses for idx
K = len(players)
cls_level = np.zeros(K, int); cls_level[owner] = lvl
n_own = np.bincount(owner[owner >= 0], minlength=K)          # games in each class's own file
top1 = idx[:, 0].astype(np.int64)
margin = (val[:, 0] - val[:, 1]).astype(np.float64)
ok = (owner >= 0) & (hd.hd.values <= 1) & (top1 >= 0)
print('games used', int(ok.sum()), 'of', len(ok), '| players', K, '| max idx', int(idx.max()), '| self-candidate', int((top1 == owner)[ok].sum()))
S = dict(games_used=int(ok.sum()), classes=K)


def support(Y, X):
    """per game: same-file repeats of (Y,X) other than itself, and reverse-file count of (X,Y)."""
    key = Y * K + X
    u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    same = cnt[inv] - 1
    rkey = X * K + Y
    pos = np.searchsorted(u, rkey)
    pos[pos >= len(u)] = 0
    rev = np.where(u[pos] == rkey, cnt[pos], 0)
    return same, rev


Y, X, M = owner[ok], top1[ok], margin[ok]
LY, LX = lvl[ok], cls_level[top1[ok]]
same, rev = support(Y, X)
# null: shuffle the top candidate among games of the same owner level and colour
strata = lvl[ok] * 2 + (g.color.values[ok] == 'B')
Xn = X.copy()
for s in np.unique(strata):
    m = np.where(strata == s)[0]
    Xn[m] = X[rng.permutation(m)]
same0, rev0 = support(Y, Xn)
LXn = cls_level[Xn]


def rates(mask, tag):
    d = dict(n=int(mask.sum()), share=float(mask.mean()),
             same=float((same[mask] >= 1).mean()), same_null=float((same0[mask] >= 1).mean()),
             rev=float((rev[mask] >= 1).mean()), rev_null=float((rev0[mask] >= 1).mean()),
             any=float(((same[mask] >= 1) | (rev[mask] >= 1)).mean()), any_null=float(((same0[mask] >= 1) | (rev0[mask] >= 1)).mean()),
             exact=float((LX[mask] == LY[mask]).mean()), within1=float((np.abs(LX[mask] - LY[mask]) <= 1).mean()),
             exact_null=float((LXn[mask] == LY[mask]).mean()), within1_null=float((np.abs(LXn[mask] - LY[mask]) <= 1).mean()))
    print(tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    return d


S['all'] = rates(np.ones(len(X), bool), 'ALL')
# by margin bin
qs = [0, .5, .75, .9, .95, .98, 1.0]
edges = np.quantile(M, qs)
S['margin_edges'] = [float(e) for e in edges]
bins = []
for i in range(len(qs) - 1):
    mk = (M >= edges[i]) & (M <= edges[i + 1] if i == len(qs) - 2 else M < edges[i + 1])
    d = rates(mk, f'margin q{qs[i]:.2f}-{qs[i+1]:.2f} [{edges[i]:.2f},{edges[i+1]:.2f})')
    # level agreement with / without pair support inside the bin
    sup = mk & ((same >= 1) | (rev >= 1))
    uns = mk & ~((same >= 1) | (rev >= 1))
    d.update(lo=float(edges[i]), hi=float(edges[i + 1]), q_lo=qs[i], q_hi=qs[i + 1],
             sup_n=int(sup.sum()), sup_exact=float((LX[sup] == LY[sup]).mean()), sup_within1=float((np.abs(LX[sup] - LY[sup]) <= 1).mean()),
             uns_exact=float((LX[uns] == LY[uns]).mean()), uns_within1=float((np.abs(LX[uns] - LY[uns]) <= 1).mean()))
    print('    supported', d['sup_n'], 'exact', round(d['sup_exact'], 3), '±1', round(d['sup_within1'], 3),
          '| unsupported exact', round(d['uns_exact'], 3), '±1', round(d['uns_within1'], 3))
    bins.append(d)
S['margin_bins'] = bins

# how many games does a recognised pair share? (pairs = unordered {Y,X}, games counted from both files)
a, b = np.minimum(Y, X), np.maximum(Y, X)
u, cnt = np.unique(a * K + b, return_counts=True)
pc = np.bincount(np.minimum(cnt, 50))
S['pair_games_hist'] = pc.tolist()
u0, cnt0 = np.unique(np.minimum(Y, Xn) * K + np.maximum(Y, Xn), return_counts=True)
S['pair_games_hist_null'] = np.bincount(np.minimum(cnt0, 50), minlength=51).tolist()
for t in [2, 3, 5, 10, 20]:
    print(f'games in pairs with >= {t} games: {cnt[cnt >= t].sum() / len(Y):.4f} (null {cnt0[cnt0 >= t].sum() / len(Y):.4f}); pairs {int((cnt >= t).sum())}')
S['pair_share'] = {str(t): [float(cnt[cnt >= t].sum() / len(Y)), float(cnt0[cnt0 >= t].sum() / len(Y)), int((cnt >= t).sum())] for t in [2, 3, 5, 10, 20]}

# per owner: how many of the file's games are against the most frequent recognised opponent / top 3
df = pd.DataFrame({'Y': Y, 'X': X})
c = df.groupby(['Y', 'X']).size().rename('n').reset_index()
tot = c.groupby('Y').n.sum()
top = c.sort_values('n', ascending=False).groupby('Y').n.apply(lambda s: s.head(1).sum())
top3 = c.sort_values('n', ascending=False).groupby('Y').n.apply(lambda s: s.head(3).sum())
big = tot >= 40
S['owner_top1_share'] = [float(v) for v in np.quantile((top / tot)[big], [.1, .25, .5, .75, .9, .99])]
S['owner_top3_share'] = [float(v) for v in np.quantile((top3 / tot)[big], [.1, .25, .5, .75, .9, .99])]
print('owners >=40 games: share of file vs most frequent candidate, quantiles 10/25/50/75/90/99:', np.round(S['owner_top1_share'], 3), 'top3', np.round(S['owner_top3_share'], 3))
dfn = pd.DataFrame({'Y': Y, 'X': Xn}); cn = dfn.groupby(['Y', 'X']).size().rename('n').reset_index()
topn = cn.sort_values('n', ascending=False).groupby('Y').n.apply(lambda s: s.head(1).sum()); totn = cn.groupby('Y').n.sum()
print('   null:', np.round(np.quantile((topn / totn)[totn >= 40], [.1, .25, .5, .75, .9, .99]), 3))
S['owner_top1_share_null'] = [float(v) for v in np.quantile((topn / totn)[totn >= 40], [.1, .25, .5, .75, .9, .99])]

# harvest: sides attributed to each class at a high margin, against the class's own file size
hi = M >= edges[3]            # top 10% by margin
got = np.bincount(X[hi], minlength=K)
bins_n = [5, 10, 20, 40, 80, 160, 400, 5000]
harv = []
for i in range(len(bins_n) - 1):
    mk = (n_own >= bins_n[i]) & (n_own < bins_n[i + 1])
    harv.append(dict(lo=bins_n[i], hi=bins_n[i + 1], players=int(mk.sum()), own=int(n_own[mk].sum()), found=int(got[mk].sum()),
                     found_per_own=float(got[mk].sum() / max(1, n_own[mk].sum()))))
    print('own games', bins_n[i], '-', bins_n[i + 1], harv[-1])
S['harvest'] = harv
S['harvest_margin'] = float(edges[3])
json.dump(S, open(out_json, 'w'))
