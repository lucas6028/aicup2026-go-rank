# Leader's label-free transfer check: does the opponent-move signal agree with the own-move CNN
# as much on the 800 real test questions as on dev questions? No labels used.
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'src')
import evalkit as ek
from scipy.stats import spearmanr

def load(p):
    z = np.load(p); return z['gid'].astype(np.int64), z['logp'].astype(np.float64)

def qmean_E(gid, logp, groups):
    idx = pd.Series(np.arange(len(gid)), index=gid)
    out = []
    for g in groups:
        lp = logp[idx.loc[g].to_numpy()].mean(0)          # meanlogp over games
        p = np.exp(lp - lp.max()); p /= p.sum()
        out.append((p * np.arange(10)).sum())
    return np.array(out)

P = 'data/preds/'
src = {'cnn': P + 'cnn_v2/cnn_v2_%s.npz', 'opp': P + 'permove/permove_pc_opp_%s.npz',
       'pm_own': P + 'permove/permove_pc_%s.npz', 'opp15': P + 'permove/permove_opp_%s.npz', 'own15': P + 'permove/permove_%s.npz'}
# dev: first 5 draws, 380 questions each
d = ek.load_draws('data/draws_dev_core_200_0.npz')
dev_groups, dev_lab = [], []
for r in range(5):
    dev_groups += ek.draw_questions(d, r); dev_lab += list(d['label'][r])
te = pd.read_csv('data/test_games.csv', usecols=['gid', 'question_id'])
te_groups = [g.gid.to_numpy(np.int64) for _, g in te.groupby('question_id', sort=False)]
E = {}
for split, groups in [('dev', dev_groups), ('test', te_groups)]:
    for k, pat in src.items():
        g, lp = load(pat % split); E[(split, k)] = qmean_E(g, lp, groups)
for split in ['dev', 'test']:
    a, b, c = E[(split, 'cnn')], E[(split, 'opp')], E[(split, 'pm_own')]
    print('%-4s n=%4d  rho(cnn,opp)=%.3f  rho(cnn,pm_own)=%.3f  rho(pm_own,opp)=%.3f  | mean/sd E: cnn %.2f/%.2f opp %.2f/%.2f' % (
        split, len(a), spearmanr(a, b)[0], spearmanr(a, c)[0], spearmanr(c, b)[0], a.mean(), a.std(), b.mean(), b.std()))
lab = np.array(dev_lab)
print('dev rho(label,cnn)=%.3f rho(label,opp)=%.3f rho(label,pm_own)=%.3f' % (
    spearmanr(lab, E[('dev','cnn')])[0], spearmanr(lab, E[('dev','opp')])[0], spearmanr(lab, E[('dev','pm_own')])[0]))
for split in ['dev', 'test']:
    a, b, c = E[(split, 'cnn')], E[(split, 'opp15')], E[(split, 'own15')]
    print('%-4s rank-015: rho(cnn,opp15)=%.3f rho(own15,opp15)=%.3f rho(opp19,opp15)=%.3f | E opp15 %.2f/%.2f' % (
        split, spearmanr(a, b)[0], spearmanr(c, b)[0], spearmanr(E[(split,'opp')], b)[0], b.mean(), b.std()))
print('dev rho(label,opp15)=%.3f rho(label,own15)=%.3f' % (spearmanr(lab, E[('dev','opp15')])[0], spearmanr(lab, E[('dev','own15')])[0]))
# noise floor: the same correlations per dev draw (380 questions each) and on test halves (public/private)
for k in ['opp', 'opp15', 'pm_own']:
    r = [spearmanr(E[('dev','cnn')][i*380:(i+1)*380], E[('dev',k)][i*380:(i+1)*380])[0] for i in range(5)]
    tq = te.drop_duplicates('question_id').reset_index(drop=True)
    print('rho(cnn,%-6s) per dev draw: %s  | test 800: %.3f' % (k, ' '.join('%.3f' % x for x in r), spearmanr(E[('test','cnn')], E[('test',k)])[0]))
