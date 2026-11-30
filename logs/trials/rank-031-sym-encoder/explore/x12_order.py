"""Label-free: is the order of the games inside a TEST question (sgf_1 .. sgf_n) informative (e.g. chronological)?
Per question: slope of a per-game quantity on the game index k (centred, k scaled to [-0.5, 0.5]); mean slope over
questions against a permutation null (k shuffled inside each question). Quantities: expected level of the player's own
side (cnn_v2, permove), of the opponent's side (cnn_v2_opp, permove_opp), game length, last-move-by-player, HD flag,
and the level of the confidently recognised opponent."""
import os, sys
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'; os.environ['IDPIPE_RUNS'] = 'all:sid_all_d20,sid_all_w192'
import idpipe
rng = np.random.default_rng(0)
tg = pd.read_csv('data/test_games.csv').sort_values('gid').reset_index(drop=True)
lev = np.arange(10.0)
def elev(f):
    z = np.load(f); o = np.argsort(z['gid']); lp = z['logp'][o].astype(np.float64)
    assert (z['gid'][o] == tg['gid'].to_numpy()).all()
    p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    return p @ lev
Q = {'own level (cnn_v2)': elev('data/preds/cnn_v2/cnn_v2_test.npz'), 'own level (permove)': elev('data/preds/permove/permove_test.npz'),
     'opp level (cnn_v2_opp)': elev('data/preds/cnn_v2/cnn_v2_opp_test.npz'), 'opp level (permove_opp)': elev('data/preds/permove/permove_opp_test.npz'),
     'game length': tg['n_moves'].to_numpy(float), 'HD1 flag': (tg['hd'] == 1).to_numpy(float),
     'player made the last move': (((tg['n_moves'] - 1) % 2 == 0) == (tg['color'] == 'B')).to_numpy(float)}
P, PB = idpipe._load_params()
X = idpipe.Ctx('all')
lab = X.load('idc_lab_test.npz')
p, pn = idpipe.lab_probs(lab['idx'][:, :12], lab['val'][:, :12], P['a'], P['c0'])
o = np.argsort(lab['rows']); assert (lab['rows'][o] - X.N == tg['gid'].to_numpy()).all()
rec = np.where(p[o, 0] >= 0.8, X.plevel[lab['idx'][o, 0]].astype(float), np.nan)
Q['recognised opp label (p>=0.8)'] = rec
qid = tg['question_id'].to_numpy(); k = tg['k'].to_numpy(); n = tg['num_games'].to_numpy()
grp = [np.flatnonzero(qid == q) for q in pd.unique(qid)]
def mean_slope(v, kk):
    num = den = 0.0; sl = []
    for g in grp:
        m = np.isfinite(v[g])
        if m.sum() < 3: continue
        x = (kk[g][m] - 1) / (n[g][0] - 1) - 0.5
        y = v[g][m]
        x = x - x.mean()
        if (x ** 2).sum() == 0: continue
        sl.append((x * (y - y.mean())).sum() / (x ** 2).sum())
    return float(np.mean(sl)), len(sl)
print('test: %d questions; slope = change of the quantity from the first to the last game of a question' % len(grp))
for name, v in Q.items():
    s, m = mean_slope(v, k)
    null = []
    for _ in range(300):
        kk = k.copy()
        for g in grp: kk[g] = rng.permutation(kk[g])
        null.append(mean_slope(v, kk)[0])
    null = np.array(null)
    print('  %-32s mean slope %+.4f over %3d questions | null sd %.4f | z %+.2f' % (name, s, m, null.std(), (s - null.mean()) / null.std()))
# first half vs second half of the question by size
for name in ('own level (cnn_v2)', 'opp level (permove_opp)'):
    v = Q[name]
    for nn in (5, 10, 15, 20):
        d = [v[g][k[g] > nn / 2].mean() - v[g][k[g] <= nn / 2].mean() for g in grp if n[g][0] == nn]
        print('     %s, n=%2d: second half minus first half %+.3f +- %.3f' % (name, nn, np.mean(d), np.std(d) / np.sqrt(len(d))))
