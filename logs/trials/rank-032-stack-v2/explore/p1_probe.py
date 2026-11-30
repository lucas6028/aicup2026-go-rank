"""rank-032 explore: is the OWN-side style embedding of the symmetry-trained identity encoders a level source the
stack lacks? CALIB only (reads calib labels for the score; training labels of gallery players for the probe).

Encoders: validation gallery (calib players are never classes). Probe = multinomial logistic regression on the two
encoders' embeddings (512-d, standardised), fitted on the encoders' HELD-OUT games of gallery players (val_gids;
the encoder never trained on those games). Per-game log-probabilities on the calib pool games are aggregated like a
'logp' source: question logit = tau * mean logp (+ nothing else); tau by 2-fold over calib players.
Reference with the same rule: the rank-013 CNNs (the stack's `cnn` source) and the frozen stack.
"""
import os, sys
import numpy as np
import torch
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import evalkit as ek, oppid, stacker
from scipy.optimize import minimize_scalar, minimize
torch.set_num_threads(4)
RUNS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['sid_val_d20_sym', 'sid_val_w192_sym']
g, _ = oppid.load_train(); y = g['y'].to_numpy(); pid_all = g['player_id'].to_numpy()
vg = np.load('data/sid/%s/val_gids.npy' % RUNS[0])
for r in RUNS[1:]:
    assert np.array_equal(vg, np.load('data/sid/%s/val_gids.npy' % r))
cls = set(open('data/sid/%s/classes.txt' % RUNS[0], encoding='utf8').read().split())
d = stacker.calib_draws(R=200, seed=0); RR = 8
gids = np.asarray(d['gids'], np.int64); n = d['n']; lab = d['label'][:RR]; pidq = d['pid'][:RR]
Q = n.shape[1]; tot = int(n[:RR].sum()); gq = gids[:tot]
cal_g = np.unique(gq)
assert not (set(pid_all[cal_g]) & cls), 'calib players must not be classes'
assert not np.isin(cal_g, vg).any()
def emb(rows):
    o = np.argsort(rows); out = []
    for r in RUNS:
        e = np.load('data/sid/%s/emb_train_own.npy' % r, mmap_mode='r')
        x = np.asarray(e[rows[o]], np.float32); xx = np.empty_like(x); xx[o] = x; out.append(xx)
    return np.concatenate(out, 1)
Xtr, ytr = emb(vg), y[vg]
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
Xtr = (Xtr - mu) / sd; Xc = (emb(cal_g) - mu) / sd
print('probe: %d held-out games of %d gallery players, %d dims | calib games %d' % (len(vg), len(set(pid_all[vg])), Xtr.shape[1], len(cal_g)), flush=True)
def fit_probe(wd):
    torch.manual_seed(0)
    X = torch.tensor(Xtr); Y = torch.tensor(ytr); W = torch.zeros(X.shape[1], 10, requires_grad=True); b = torch.zeros(10, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, history_size=20, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); l = torch.nn.functional.cross_entropy(X @ W + b, Y) + wd * (W * W).sum(); l.backward(); return l
    opt.step(closure)
    with torch.no_grad():
        lp = torch.log_softmax(torch.tensor(Xc) @ W + b, 1).numpy().astype(np.float64)
        tr = (torch.argmax(X @ W + b, 1) == Y).float().mean().item()
    return lp, tr
starts = np.concatenate([[0], np.cumsum(n[:RR].ravel())[:-1]]); nn_ = n[:RR].ravel().astype(float)
labf = lab.ravel(); players = np.unique(pidq); pi = np.searchsorted(players, pidq).ravel()
half = (np.random.default_rng(0).permutation(len(players)) < len(players) // 2)[pi]
def qmean(lp_games, sg):
    rows = lp_games[np.searchsorted(sg, gq)]
    return np.add.reduceat(rows, starts, axis=0) / nn_[:, None]
def ce(z, m):
    z = z - np.logaddexp.reduce(z, 1, keepdims=True); return -z[m, labf[m]].mean()
def score1(qs):                       # one source: tau * n^a * mean logp; (tau, a) 2-fold by player
    out = np.zeros(len(labf))
    for m in (half, ~half):
        f = lambda p: ce(np.exp(p[0]) * nn_[:, None] ** p[1] * qs, m)
        p = minimize(f, [0.0, 0.5], method='Nelder-Mead').x
        out[~m] = ek.per_question_score(ek.decode_expscore((np.exp(p[0]) * nn_[:, None] ** p[1] * qs)[~m]), labf[~m])
    return out
def score2(qa, qb):
    out = np.zeros(len(labf))
    for m in (half, ~half):
        f = lambda p: ce(np.exp(p[0]) * nn_[:, None] ** p[2] * qa + np.exp(p[1]) * nn_[:, None] ** p[2] * qb, m)
        p = minimize(f, [0.0, 0.0, 0.5], method='Nelder-Mead', options=dict(maxiter=600)).x
        z = np.exp(p[0]) * nn_[:, None] ** p[2] * qa + np.exp(p[1]) * nn_[:, None] ** p[2] * qb
        out[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), labf[~m])
    return out
def boot(x, B=400):
    rng = np.random.default_rng(0); s = np.bincount(pi, weights=x, minlength=len(players)); c = np.bincount(pi, minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players))); return float((s[ix].sum(1) / c[ix].sum(1)).std())
sg, a, _ = stacker.game_table('cnn', 'calib'); q_cnn = qmean(a, sg); s_cnn = score1(q_cnn)
gl = y[cal_g]
print('cnn (v2 + v2b): per-game top-1 %.3f | question score %.4f +- %.4f' % ((a[np.searchsorted(sg, cal_g)].argmax(1) == gl).mean(), s_cnn.mean(), boot(s_cnn)), flush=True)
st = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:RR].astype(np.float64).reshape(-1, 10)
s_st = ek.per_question_score(ek.decode_expscore(st), labf)
print('frozen stack (fitted on dev): %.4f +- %.4f' % (s_st.mean(), boot(s_st)), flush=True)
for wd in (1e-3,):
    lp, tr = fit_probe(wd)
    q_p = qmean(lp, cal_g); s_p = score1(q_p); s_b = score2(q_cnn, q_p)
    print('probe wd %g: train top-1 %.3f | calib per-game top-1 %.3f | question score %.4f +- %.4f | cnn + probe %.4f (paired to cnn %+.4f +- %.4f)' % (
        wd, tr, (lp.argmax(1) == gl).mean(), s_p.mean(), boot(s_p), s_b.mean(), (s_b - s_cnn).mean(), boot(s_b - s_cnn)), flush=True)
    # next to the frozen stack: stack logp + w * n^a * probe
    out = np.zeros(len(labf))
    for m in (half, ~half):
        f = lambda p: ce(p[0] * st + np.exp(p[1]) * nn_[:, None] ** p[2] * q_p, m)
        p = minimize(f, [1.0, -1.0, 0.5], method='Nelder-Mead', options=dict(maxiter=600)).x
        z = p[0] * st + np.exp(p[1]) * nn_[:, None] ** p[2] * q_p
        out[~m] = ek.per_question_score(ek.decode_expscore(z[~m]), labf[~m])
    o0 = np.zeros(len(labf))
    for m in (half, ~half):
        w = minimize_scalar(lambda w: ce(w * st, m), bounds=(0.2, 3), method='bounded').x
        o0[~m] = ek.per_question_score(ek.decode_expscore((w * st)[~m]), labf[~m])
    print('   stack (rescaled, 2-fold) %.4f | stack + probe %.4f | paired %+.4f +- %.4f' % (o0.mean(), out.mean(), (out - o0).mean(), boot(out - o0)), flush=True)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'p1_probe_calib.npz'), gid=cal_g, logp=lp.astype(np.float32))
