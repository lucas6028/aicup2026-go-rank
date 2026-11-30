"""rank-016 analysis of HD in training v1.1 (reads data/train_hd.csv, train_games.csv, test_games.csv, players.csv)."""
import os
import numpy as np, pandas as pd

def spearmanr(a, b):
    r = pd.Series(np.asarray(a)).rank().values; q = pd.Series(np.asarray(b)).rank().values
    return (np.corrcoef(r, q)[0, 1], None)

class LogisticRegression:
    # plain multinomial logistic regression (numpy, L-BFGS-free gradient descent, standardised, untuned)
    def __init__(self, max_iter=1000): self.it = max_iter
    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        self.classes_ = np.unique(y); Y = (y[:, None] == self.classes_[None]).astype(float)
        W = np.zeros((Z.shape[1], len(self.classes_)))
        for _ in range(2000):
            P = np.exp(Z @ W - (Z @ W).max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            W -= 0.5 * Z.T @ (P - Y) / len(Z) + 1e-4 * W
        self.W = W; return self
    def predict_proba(self, X):
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]; E = np.exp(Z @ self.W - (Z @ self.W).max(1, keepdims=True))
        return E / E.sum(1, keepdims=True)
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project\data'
LV = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
g = pd.read_csv(f'{R}/train_games.csv', usecols=['gid', 'level', 'player_id', 'color', 'n_moves'])
h = pd.read_csv(f'{R}/train_hd.csv')
assert (g.gid.values == h.gid.values).all()
g['hd'] = h.hd.values
g['lv'] = g.level.map({l: i for i, l in enumerate(LV)})
t = pd.read_csv(f'{R}/test_games.csv', usecols=['gid', 'question_id', 'color', 'n_moves', 'hd'])
pl = pd.read_csv(f'{R}/players.csv')
pd.set_option('display.width', 200)
print('== 1. HD distribution (train v1.1), count per level'); 
ct = pd.crosstab(g.level, g.hd).reindex(LV); print(ct); print((ct.div(ct.sum(1), axis=0) * 100).round(2))
print('overall', g.hd.value_counts(normalize=True).sort_index().round(4).to_dict())
print('\n== 1b. HD>=1 share per level x target colour')
g['h1'] = (g.hd >= 1).astype(int)
print(g.pivot_table(index='level', columns='color', values='h1', aggfunc='mean').reindex(LV).round(4))
print('\n== 2. In HD>=1 games: who is black? P(target = B | HD>=1) per level, and mean level of target by colour')
s = g[g.h1 == 1]
print(s.groupby('level').color.apply(lambda c: (c == 'B').mean()).reindex(LV).round(4))
print('mean level idx of target, HD>=1: black %.3f white %.3f ; HD=0 black %.3f white %.3f' % (
    s[s.color == 'B'].lv.mean(), s[s.color == 'W'].lv.mean(),
    g[(g.h1 == 0) & (g.color == 'B')].lv.mean(), g[(g.h1 == 0) & (g.color == 'W')].lv.mean()))
print('P(level idx | HD>=1, colour):'); print(pd.crosstab(s.level, s.color).reindex(LV))
# by hd value
print('\nper hd value: share target black'); print(g[g.hd >= 1].groupby('hd').color.apply(lambda c: (c == 'B').mean()).round(3))
print('\n== 3. per-player HD>=1 share vs level')
pp = g.groupby('player_id').agg(lv=('lv', 'first'), h1=('h1', 'mean'), n=('h1', 'size'))
print('spearman(player HD1 share, level) = %.3f' % spearmanr(pp.h1, pp.lv)[0], ' players', len(pp))
print(pp.groupby('lv').h1.describe()[['mean', '25%', '50%', '75%']].round(3).set_index(pd.Index(LV)))
print('share of players with zero HD>=1 games: %.3f' % (pp.h1 == 0).mean(), ' with all: %.3f' % (pp.h1 == 1).mean())
print('\n== 4. test HD'); print(t.hd.value_counts().sort_index().to_dict(), 'HD>=2:', int((t.hd >= 2).sum()))
print('test share by colour:', t.groupby('color').hd.apply(lambda x: (x >= 1).mean()).round(4).to_dict())
q = t.groupby('question_id').agg(h1=('hd', lambda x: (x >= 1).mean()), n=('hd', 'size'))
print('test question HD1 share: mean %.3f, share of Q with 0: %.3f, >0.5: %.3f' % (q.h1.mean(), (q.h1 == 0).mean(), (q.h1 > .5).mean()))
print('train HD>=1 share overall %.4f (test %.4f)' % (g.h1.mean(), (t.hd >= 1).mean()))
print('\n== 5. game length')
print(g.groupby('h1').n_moves.describe().round(1)); print(g.groupby(['level', 'h1']).n_moves.mean().unstack().reindex(LV).round(1))
print('test:', t.groupby(t.hd >= 1).n_moves.mean().round(1).to_dict())
print('\n== 6. player-disjoint level signal of per-question HD share')
rng = np.random.default_rng(0)
nq = t.groupby('question_id').size().values
def build(split, per_player):
    ids = set(pl[pl.split == split].player_id)
    X, y, P = [], [], []
    sub = g[g.player_id.isin(ids)]
    for pid, d in sub.groupby('player_id'):
        for col in ('B', 'W'):
            dd = d[d.color == col]
            if len(dd) < 5: continue
            for _ in range(per_player):
                n = min(len(dd), int(rng.choice(nq)))
                ix = rng.choice(len(dd), n, replace=False)
                x = dd.h1.values[ix]
                X.append([x.mean(), x.mean() * (col == 'B'), col == 'B']); y.append(dd.lv.iloc[0]); P.append(pid)
    return np.array(X, float), np.array(y)
print('splits in players.csv:', pl.split.value_counts().to_dict())
Xtr, ytr = build('train', 2); Xva, yva = build('val', 3)
def score(pred, y):
    d = np.abs(pred - y); return np.where(d == 0, 1, np.where(d == 1, np.exp(-1), 0)).mean()
base = np.bincount(ytr).argmax()
print('train Q', len(ytr), 'val Q', len(yva), ' majority-class score %.4f' % score(np.full(len(yva), base), yva))
for name, cols in [('HD1 share', [0]), ('HD1 share + colour + share*black', [0, 1, 2])]:
    m = LogisticRegression(max_iter=1000).fit(Xtr[:, cols], ytr)
    pr = m.predict_proba(Xva[:, cols]); cls = m.classes_
    am = cls[pr.argmax(1)]
    ex = np.array([[np.exp(-1) if abs(a - b) == 1 else float(a == b) for b in cls] for a in range(10)])
    es = np.argmax(pr @ ex[cls][:, :].T[:, :10] if False else pr @ np.array([[1.0 if a == c else (np.exp(-1) if abs(a - c) == 1 else 0) for a in range(10)] for c in cls]), 1)
    print('%-34s argmax score %.4f acc %.4f expscore-decode %.4f | spearman(share,level) %.3f' % (
        name, score(am, yva), (am == yva).mean(), score(es, yva), spearmanr(Xva[:, 0], yva)[0]))
print('mean level idx by val question HD1 share bucket:')
b = pd.cut(Xva[:, 0], [-.01, 0, .25, .5, .75, 1.0]); print(pd.Series(yva).groupby(b).agg(['mean', 'size']).round(3))
