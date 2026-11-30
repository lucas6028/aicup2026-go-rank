"""Gallery testbed (rank-030 e1): direction A alone for one test-like question per labelled player, with the pool-B
products of fit e2dp and of fit r31s2 (all-players gallery), by the size of the player's file.
Does the new evidence read small-file players differently (the population that test has and dev / calib lack)?
Training labels only. The target's own confident sides are taken out of every candidate's personal profile.
(Pool-B probabilities are the encoder + opening scores through the pool-B softmax, not the identity model with
exemplars that query sides get in the real pipeline.)"""
import os, sys, json
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, evalkit as ek
SZ = (5, 10, 15, 20)
g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize(); y = g['y'].to_numpy(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hdv == 0, 0, np.where(hdv == 1, np.where(is_b, 1, 2), 3)); FLIP = np.array([0, 2, 1, 3])
Pj = json.load(open('logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json')); rho = np.array(Pj['rho'])
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
games_of = lambda T: order[s0[T]:s1[T]]
rng = np.random.default_rng(7)
ok = hdv <= 1
Q = []
for T in range(len(players)):
    gt = games_of(T); gt = gt[ok[gt]]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    m = max(len(gb), len(gw))
    if m < 5: continue
    col = gb if len(gb) > len(gw) else (gw if len(gw) > len(gb) else (gb if rng.integers(2) else gw))
    n = int(rng.choice([s for s in SZ if s <= m]))
    Q.append((T, m, n, np.sort(rng.choice(col, n, replace=False))))
print('questions:', len(Q), flush=True)

def evidence(tag):
    fit = json.load(open('logs/trials/rank-024-loo-gallery-fpp/fit_%s.json' % tag)); kappa = fit['pp']['kappa']; thr = fit['pp']['thr']
    lab = np.load('data/oppid/all/ens_lab_poolB_%s.npz' % tag); rows = lab['rows']; idx = lab['idx'][:, :12]; val = lab['val'][:, :12]
    assert (rows == np.arange(N)).all()
    lg = Pj['a_ref'] * val.astype(np.float64); lg[~np.isfinite(lg)] = -1e30
    mxv = np.maximum(lg.max(1), Pj['c0_ref']); e = np.exp(lg - mxv[:, None]); en = np.exp(Pj['c0_ref'] - mxv); Z = e.sum(1) + en
    p = e / Z[:, None]; pn = en / Z
    k = p[:, 0] >= thr; rk = rows[k]; who = idx[k, 0]; w = p[k, 0]; owner = pid[rk]
    Npp = np.zeros((len(players), 4, 10))
    np.add.at(Npp, (owner, cond[rk], plevel[who]), w); np.add.at(Npp, (who, FLIP[cond[rk]], plevel[owner]), w)
    Pm = Npp.sum(0) + 0.5; Pm /= Pm.sum(1, keepdims=True); tab = rho * Pm[:, None, :]; tab = tab / tab.sum(2, keepdims=True)
    emp = np.zeros((4, 10, 10)); np.add.at(emp, (np.repeat(np.arange(4), len(players)), np.tile(plevel, 4)), Npp.transpose(1, 0, 2).reshape(-1, 10))
    pi0 = (emp + 5.0 * tab) / (emp.sum(2, keepdims=True) + 5.0)
    conf_w = np.zeros(N); conf_w[rk] = w; conf_who = np.full(N, -1); conf_who[rk] = who
    LA = np.zeros((len(Q), 10)); REC = np.zeros(len(Q)); LEVREC = np.full(len(Q), np.nan); SMALL = np.zeros(len(Q))
    nown = (s1 - s0)
    for qi, (T, m, n, r) in enumerate(Q):
        c = cond[r]; cf = FLIP[c]; ii = idx[r]; lev = plevel[ii]
        base = np.stack([rho.ravel()[c[:, None] * 100 + lev + 10 * t] for t in range(10)], 2)
        Ng = Npp[ii, cf[:, None]].copy()
        own = games_of(T); own = own[conf_who[own] >= 0]
        for G, fc, ww in zip(conf_who[own], FLIP[cond[own]], conf_w[own]):
            mm = (ii == G) & (cf[:, None] == fc)
            Ng[mm, plevel[T]] -= ww
        Ng = np.maximum(Ng, 0)
        p0 = pi0[cf[:, None], lev]
        rr = (Ng + kappa * p0) / ((Ng.sum(2)[..., None] + kappa) * p0)
        LA[qi] = np.log(pn[r][:, None] + (p[r][..., None] * base * rr).sum(1)).sum(0)
        conf = p[r, 0] > 0.5
        REC[qi] = conf.mean()
        if conf.any():
            LEVREC[qi] = plevel[ii[conf, 0]].mean(); SMALL[qi] = (nown[ii[conf, 0]] < 40).mean()
    return LA, REC, LEVREC, SMALL

L = np.array([plevel[q[0]] for q in Q]); M = np.array([q[1] for q in Q]); NQ = np.array([q[2] for q in Q])
lev = np.arange(10.)
def ml(a):
    a = a - np.logaddexp.reduce(a, -1, keepdims=True); return np.exp(a) @ lev
res = {t: evidence(t) for t in ('e2dp', 'r31s2')}
A1, A2 = res['e2dp'][0], res['r31s2'][0]
sc = lambda a: ek.per_question_score(ek.decode_expscore(a), L)
s1_, s2_, sm = sc(A1), sc(A2), sc((A1 + A2) / 2)
print('A alone, uniform prior, %d gallery questions: e2dp %.4f | r31s2 %.4f | mean of the two %.4f (paired to e2dp %+.4f +- %.4f)' % (
    len(Q), s1_.mean(), s2_.mean(), sm.mean(), (sm - s1_).mean(), (sm - s1_).std() / np.sqrt(len(Q))))
print('%-22s %6s | %7s %7s %7s | paired mean-e2dp | level shift r31s2-e2dp | recognised share e2dp r31s2 | small-file share of the recognised e2dp r31s2' % ('file (max games/colour)', 'n', 'e2dp', 'r31s2', 'mean'))
for lo, hi in ((5, 9), (10, 19), (20, 39), (40, 79), (80, 10**9)):
    m = (M >= lo) & (M <= hi)
    d = (sm - s1_)[m]
    print('%-22s %6d | %.4f  %.4f  %.4f | %+.4f +- %.4f | %+.4f | %.3f %.3f | %.3f %.3f' % (
        '%d-%s' % (lo, hi if hi < 10**8 else '+'), m.sum(), s1_[m].mean(), s2_[m].mean(), sm[m].mean(), d.mean(), d.std() / np.sqrt(m.sum()),
        (ml(A2) - ml(A1))[m].mean(), res['e2dp'][1][m].mean(), res['r31s2'][1][m].mean(), np.nanmean(res['e2dp'][3][m]), np.nanmean(res['r31s2'][3][m])))
print('by true level: level shift r31s2 - e2dp and signed error of each')
for t in range(10):
    m = L == t
    print('  level %d (%4d): shift %+.4f | mean level error e2dp %+.3f r31s2 %+.3f | score e2dp %.3f r31s2 %.3f mean %.3f' % (
        t, m.sum(), (ml(A2) - ml(A1))[m].mean(), (ml(A1) - L)[m].mean(), (ml(A2) - L)[m].mean(), s1_[m].mean(), s2_[m].mean(), sm[m].mean()))
for k in SZ:
    m = NQ == k
    print('  n=%2d (%4d): shift %+.4f | score e2dp %.4f r31s2 %.4f mean %.4f' % (k, m.sum(), (ml(A2) - ml(A1))[m].mean(), s1_[m].mean(), s2_[m].mean(), sm[m].mean()))
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'x14_testbed.npz'), L=L, M=M, N=NQ, A1=A1, A2=A2)
