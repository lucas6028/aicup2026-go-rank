"""How much does the OTHER side's level sharpen identity? (identity only + training labels of gallery players; val config)

Held-out own sides of gallery players (true player known). For the subset whose anonymous opponent is confidently
recognised (pool-B top p >= 0.8) as labelled player X, re-weight the identity posterior of the own side by
rho[cond', level_X, level_k] (how often a player of candidate k's level meets one of X's level), and by k's personal
profile. This is the reverse of direction A, and it is what a level-consistent self-training teacher would use on
anonymous sides (there the owner's level is always known)."""
import os, sys, json
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'; os.environ['IDPIPE_RUNS'] = 'val:sid_val_d20,sid_val_w192'
import idpipe
P, PB = idpipe._load_params()
X = idpipe.Ctx('val'); X.classes()
rho = P['rho']
fj = idpipe.fit_get('w', 'v', 'norm')
# identity model on the held-out own sides (as fit_idc evaluates it): rebuild idc logits for set 'val'
lab = X.load('enc_lab_val.npz')
import pandas as pd
nb = X.load('nb_val.npz') if os.path.exists(X.path('nb_val.npz')) else None
print('enc_lab_val', {k: v.shape for k, v in lab.items()}, 'nb_val', None if nb is None else {k: v.shape for k, v in nb.items()})
rows, idx, nn = lab['rows'], lab['idx'], lab['val'].astype(np.float64)
truth = X.pid[rows]
# simple posterior from the encoder scores alone (softmax over the 50 candidates + nobody at c0): enough for a relative read
def post(sc, a=1.0, c0=2.0):
    return idpipe.lab_probs(idx, sc, a, c0)
p0, pn0 = post(lab['val'])
top1 = (idx[np.arange(len(rows)), p0.argmax(1)] == truth).mean()
print('held-out own sides %d | encoder-only posterior: top-1 %.4f, truth in the 50: %.4f' % (len(rows), top1, (idx == truth[:, None]).any(1).mean()))
# the opponent side of the same games, from pool B
labB = X.load('ens_lab_poolB.npz')
posB = np.full(X.N, -1); posB[labB['rows']] = np.arange(len(labB['rows']))
pb, pnb = idpipe.lab_probs(labB['idx'][:, :12], labB['val'][:, :12], PB['a'], PB['c0'])
j = posB[rows]; assert (j >= 0).all()
conf = pb[j, 0] >= 0.8
oppX = labB['idx'][j, 0]
levX = X.plevel[oppX]
c_own = X.cond[rows]                      # condition seen from the held-out side's owner (the true player)
print('opponent confidently recognised for %.3f of the held-out sides' % conf.mean())
Npp, pi0, nconf = idpipe.pp_tables(X, PB, 0.8)
kappa = 30.0
lev_k = X.plevel[idx]                     # [n, 50]
# P(opponent level = levX | candidate k is the player, cond) ~ rho[c, level_k, levX] (rho is a lift: owner level t, opp level l)
lift = rho[c_own[:, None], lev_k, levX[:, None]]
Ng = Npp[idx, c_own[:, None]]                                 # [n, 50, 10] k's own counts by opponent level, k as owner
p0k = pi0[c_own[:, None], lev_k]
ratio = (np.take_along_axis(Ng, levX[:, None, None], 2)[..., 0] + kappa * np.take_along_axis(p0k, levX[:, None, None], 2)[..., 0]) / (
    (Ng.sum(2) + kappa) * np.take_along_axis(p0k, levX[:, None, None], 2)[..., 0])
for name, wgt in (('level lift', lift), ('level lift x personal profile', lift * ratio)):
    p1 = p0 * wgt; Z = p1.sum(1) + pn0; p1 = p1 / Z[:, None]
    m = conf
    t0 = (idx[m][np.arange(m.sum()), p0[m].argmax(1)] == truth[m]).mean()
    t1 = (idx[m][np.arange(m.sum()), p1[m].argmax(1)] == truth[m]).mean()
    it = (idx[m] == truth[m][:, None])
    lp0 = np.log(np.maximum((p0[m] * it).sum(1), 1e-12)).mean(); lp1 = np.log(np.maximum((p1[m] * it).sum(1), 1e-12)).mean()
    print('%-30s on the %d sides with a recognised opponent: top-1 %.4f -> %.4f | mean log p(truth) %.3f -> %.3f | share p(top) > 0.5: %.3f -> %.3f, > 0.8: %.3f -> %.3f' % (
        name, m.sum(), t0, t1, lp0, lp1, (p0[m].max(1) > 0.5).mean(), (p1[m].max(1) > 0.5).mean(), (p0[m].max(1) > 0.8).mean(), (p1[m].max(1) > 0.8).mean()))
