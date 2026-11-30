"""A11 visits pilot: Delta = mean over (own_loss_mean, own_loss_median, own_frac_gt3) of |Spearman(level, f_8)| - |Spearman(level, f_1)|,
paired bootstrap over players (2000 resamples, seed 0). Rule: MADE iff Delta >= +0.05 and p5 >= +0.02. Run from Task2_Project/."""
import glob
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata

P = 'logs/trials/rank-018-engine-pointloss/pilot_a11/'
LV = {l: i for i, l in enumerate(['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D'])}
pil = pd.read_csv(P + 'pilot_games.csv')
parts = [np.load(f) for f in sorted(glob.glob(P + 'v8_chunk*.npz'))]
gid8 = np.concatenate([p['gid'] for p in parts])
f8 = np.concatenate([p['feat'] for p in parts])[:, [0, 1, 3]]
secs = sum(float(p['seconds']) for p in parts)
nev = sum(int(p['n_evals']) for p in parts)
b = np.load('data/engine/engine_calib.npz')
pos = {int(g): i for i, g in enumerate(b['gid'])}
f1 = b['feat'][[pos[int(g)] for g in gid8]][:, [0, 1, 3]]
meta = pil.drop_duplicates('gid').set_index('gid').loc[gid8]
lev = meta['level'].map(LV).to_numpy()
ply = meta['player_id'].to_numpy()
names = ['own_loss_mean', 'own_loss_median', 'own_frac_gt3']
n = len(gid8)
print('n games', n, 'players', len(set(ply)), 'turn-evals/s %.1f' % (nev / secs), 'levels', np.bincount(lev))


def rho(x, y):
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def delta(idx):
    d = [abs(rho(lev[idx], f8[idx, k])) - abs(rho(lev[idx], f1[idx, k])) for k in range(3)]
    return np.mean(d), d


allr = np.arange(n)
D, dk = delta(allr)
for k, nm in enumerate(names):
    print('%-15s rho1 %+.3f  rho8 %+.3f  diff %+.3f' % (nm, spearmanr(lev, f1[:, k])[0], spearmanr(lev, f8[:, k])[0], dk[k]))
print('mean |loss| 1 visit %.3f, 8 visits %.3f' % (f1[:, 0].mean(), f8[:, 0].mean()))
rng = np.random.default_rng(0)
up = np.unique(ply)
groups = {p: np.nonzero(ply == p)[0] for p in up}
bs = []
for _ in range(2000):
    pick = rng.choice(up, len(up), replace=True)
    bs.append(delta(np.concatenate([groups[p] for p in pick]))[0])
bs = np.array(bs)
p5 = np.percentile(bs, 5)
print('Delta %+.4f  bootstrap p5 %+.4f  p50 %+.4f p95 %+.4f' % (D, p5, np.median(bs), np.percentile(bs, 95)))
print('CASE', 'MADE' if (D >= 0.05 and p5 >= 0.02) else 'DROPPED')
