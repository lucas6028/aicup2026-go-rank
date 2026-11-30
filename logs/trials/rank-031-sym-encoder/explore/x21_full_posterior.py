"""Direction A from the FULL identity posterior (all classes, no top-12 cut, a small 'nobody' share). CALIB only.

x20 says about 65% of the anonymous opponents are classes of the validation-gallery encoder, while the pipeline's
identity model gives 'nobody' 0.71 of the mass. Here every opponent side gets the softmax over all classes (two
encoders, mean of the logits, temperature T), summed by the classes' labels into an opponent-level distribution q(l),
and the game's evidence for the owner's level t is log((1 - f) + f * sum_l q(l) rho[c, l, t]) with the pipeline's
pairing table rho. Two numbers (T, f), chosen by the calib cross-entropy of stack + this, 2-fold by player.
Compared with the pipeline's direction A (fit e2dp) in the same harness. Reads calib labels."""
import os, sys, json
import numpy as np
import torch
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, evalkit as ek, stacker
from scipy.optimize import minimize
torch.set_num_threads(4)
RUNS = ['sid_val_d20_sym', 'sid_val_w192_sym']
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize(); y = g['y'].to_numpy(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hdv == 0, 0, np.where(hdv == 1, np.where(is_b, 1, 2), 3))
Pj = json.load(open('logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json')); rho = np.array(Pj['rho']).reshape(4, 10, 10)   # [c, l_opp, t]? checked below
d = stacker.calib_draws(R=200, seed=0); RR = 8
gids = np.asarray(d['gids'], np.int64); n = d['n'][:RR].ravel(); lab = d['label'][:RR].ravel(); pidq = d['pid'][:RR].ravel()
tot = int(n.sum()); gq = gids[:tot]; starts = np.concatenate([[0], np.cumsum(n)[:-1]])
ug = np.unique(gq); pos = np.searchsorted(ug, gq)
cls = open('data/sid/%s/classes.txt' % RUNS[0], encoding='utf8').read().split()
pl_index = {p: i for i, p in enumerate(players)}
clev = torch.tensor(plevel[[pl_index[c] for c in cls]])
onehot = torch.zeros(len(cls), 10); onehot[torch.arange(len(cls)), clev] = 1
LG = 0
for r in RUNS:
    assert open('data/sid/%s/classes.txt' % r, encoding='utf8').read().split() == cls
    ck = torch.load('data/sid/%s/best.pth' % r, map_location='cpu', weights_only=False)
    W = torch.nn.functional.normalize(ck['model']['W'].float(), dim=1)
    e = torch.nn.functional.normalize(torch.tensor(np.asarray(np.load('data/sid/%s/emb_train_opp.npy' % r, mmap_mode='r')[ug], np.float32)), dim=1)
    LG = LG + 24.0 * e @ W.t() / len(RUNS)
print('calib games %d | classes %d' % (len(ug), len(cls)), flush=True)
c_g = cond[ug]
# rho layout as the pipeline uses it: rho.ravel()[c * 100 + lev + 10 * t]  ->  index [c, t, lev]
rho_ctl = np.array(Pj['rho']).ravel().reshape(4, 10, 10)            # [c, t, lev]
def evidence(T, f, topk=None):
    lg = LG * T
    if topk:
        v, i = lg.topk(topk, 1); p = torch.softmax(v, 1); q = torch.zeros(len(lg), 10).scatter_add_(1, clev[i], p)
    else:
        q = torch.softmax(lg, 1) @ onehot
    q = q.numpy().astype(np.float64)                                  # [G, 10] opponent-level distribution
    lr = np.einsum('gl,gtl->gt', q, rho_ctl[c_g])                     # sum_l q(l) rho[c, t, l]
    ev = np.log((1 - f) + f * lr)
    ev[c_g == 3] = 0.0
    return np.add.reduceat(ev[pos], starts, axis=0), q
stk = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:RR].astype(np.float64).reshape(-1, 10)
stk = stk - np.logaddexp.reduce(stk, 1, keepdims=True)
Areal = np.load('data/oppid/val/LL_calib_e2dp.npz')['LLa'][:RR].reshape(-1, 10)
players_q = np.unique(pidq); pi = np.searchsorted(players_q, pidq)
half = (np.random.default_rng(0).permutation(len(players_q)) < len(players_q) // 2)[pi]
def ce(z, m=None):
    z = z - np.logaddexp.reduce(z, 1, keepdims=True); v = -z[np.arange(len(lab)), lab]; return v.mean() if m is None else v[m].mean()
def boot(x, B=400):
    rng = np.random.default_rng(0); s = np.bincount(pi, weights=x, minlength=len(players_q)); c = np.bincount(pi, minlength=len(players_q)).astype(float)
    ix = rng.integers(0, len(players_q), (B, len(players_q))); return float((s[ix].sum(1) / c[ix].sum(1)).std())
def two(parts):
    out = np.zeros(len(lab))
    for m in (half, ~half):
        w = minimize(lambda p: ce(sum(pp * x for pp, x in zip(p, parts)), m), [1.0] * len(parts), method='Nelder-Mead').x
        z = sum(pp * x for pp, x in zip(w, parts)); out[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), lab[~m])
    return out
def ins(parts):
    w = minimize(lambda p: ce(sum(pp * x for pp, x in zip(p, parts))), [1.0] * len(parts), method='Nelder-Mead').x
    return ce(sum(pp * x for pp, x in zip(w, parts)))
ref_a, ref_sa = two([Areal]), two([stk, Areal])
print('pipeline A alone %.4f | stack + A %.4f (CE in-sample %.4f)' % (ref_a.mean(), ref_sa.mean(), ins([stk, Areal])), flush=True)
best = None
for topk in (None, 50, 12):
    for T in (0.5, 0.75, 1.0, 1.5):
        for f in (0.3, 0.5, 0.65, 0.8, 0.95):
            LA, q = evidence(T, f, topk)
            c1 = ins([stk, LA])
            if best is None or c1 < best[0]:
                best = (c1, topk, T, f)
            print('  top %-4s T %.2f f %.2f: CE stack + this %.4f | alone %.4f' % (topk, T, f, c1, ins([LA])), flush=True)
c1, topk, T, f = best
LA, q = evidence(T, f, topk)
a_alone, s_new, s_both = two([LA]), two([stk, LA]), two([stk, Areal, LA])
print('BEST by in-sample CE: top %s T %.2f f %.2f' % (topk, T, f))
print('  this alone %.4f +- %.4f | stack + this %.4f | stack + A + this %.4f | paired (stack + A + this) - (stack + A): %+.4f +- %.4f' % (
    a_alone.mean(), boot(a_alone), s_new.mean(), s_both.mean(), (s_both - ref_sa).mean(), boot(s_both - ref_sa)))
for k in (5, 10, 15, 20):
    m = n == k
    print('  n=%2d: stack + A %.4f | stack + this %.4f | all three %.4f' % (k, ref_sa[m].mean(), s_new[m].mean(), s_both[m].mean()))
gl = y[ug]
print('opponent-level distribution q: mean max %.3f | (owner level == argmax q) %.3f' % (q.max(1).mean(), (q.argmax(1) == gl).mean()))
