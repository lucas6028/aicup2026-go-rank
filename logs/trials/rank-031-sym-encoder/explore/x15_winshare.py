"""Gallery testbed (x14's 7,680 questions, direction A alone, fit e2dp, all-players gallery): is direction A biased by
the question's share of games in which the player made the last move (mostly: won), and by how much could a correction
fitted on OTHER labelled players help? Training labels only. 5 folds by player for every fitted number."""
import os, sys
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, evalkit as ek
HERE = os.path.dirname(os.path.abspath(__file__))
z = np.load(os.path.join(HERE, 'x14_testbed.npz'))
L, M, NQ, A = z['L'], z['M'], z['N'], z['A1']
SZ = (5, 10, 15, 20)
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy(); nm = g['n_moves'].to_numpy()
last_own = ((nm - 1) % 2 == 0) == is_b                       # black moves on even indices
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
rng = np.random.default_rng(7); ok = hdv <= 1
share, hd1, black, T_of = [], [], [], []
for T in range(len(players)):                                # the same draws as x14 (same generator, same calls)
    gt = order[s0[T]:s1[T]]; gt = gt[ok[gt]]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    m = max(len(gb), len(gw))
    if m < 5: continue
    col = gb if len(gb) > len(gw) else (gw if len(gw) > len(gb) else (gb if rng.integers(2) else gw))
    n = int(rng.choice([s for s in SZ if s <= m]))
    r = np.sort(rng.choice(col, n, replace=False))
    share.append(last_own[r].mean()); hd1.append((hdv[r] == 1).mean()); black.append(float(is_b[r[0]])); T_of.append(T)
share, hd1, black = np.array(share), np.array(hd1), np.array(black)
assert len(share) == len(L)
lev = np.arange(10.)
def post(a):
    a = a - np.logaddexp.reduce(a, -1, keepdims=True); return np.exp(a)
EA = post(A) @ lev
res = L - EA
x = share - 0.5
print('questions %d | last-move share: mean %.3f sd %.3f' % (len(L), share.mean(), share.std()))
def slope(m):
    X = np.column_stack([np.ones(m.sum()), x[m]]); b, *_ = np.linalg.lstsq(X, res[m], rcond=None)
    e = res[m] - X @ b; se = np.sqrt(e.var() / (m.sum() * x[m].var()))
    return b[0], b[1], se
print('true level minus level implied by A, regressed on (share - 0.5):')
for lo, hi in ((5, 9), (10, 19), (20, 39), (40, 79), (80, 10**9)):
    m = (M >= lo) & (M <= hi); a_, b_, se = slope(m)
    print('  file %3d-%-5s (%4d): intercept %+.3f  slope %+.3f +- %.3f | mean share %.3f' % (lo, hi if hi < 10**8 else '+', m.sum(), a_, b_, se, share[m].mean()))
for k in SZ:
    m = NQ == k; a_, b_, se = slope(m)
    print('  n = %2d       (%4d): intercept %+.3f  slope %+.3f +- %.3f' % (k, m.sum(), a_, b_, se))
a_, b_, se = slope(np.ones(len(L), bool)); print('  all: intercept %+.3f slope %+.3f +- %.3f' % (a_, b_, se))
# cross-fitted correction: tilt A's evidence by c * (share - 0.5) * level (exponential tilt), c per question size, fitted by CE
fold = np.random.default_rng(1).integers(0, 5, len(L))
def ce(a): return -np.log(np.maximum(post(a)[np.arange(len(a)), L[:len(a)]], 1e-300))
sc = lambda a, l: ek.per_question_score(ek.decode_expscore(a), l)
base = sc(A, L)
out = np.zeros(len(L)); cs = []
grid = np.linspace(-1.0, 3.0, 41)
for f in range(5):
    tr, te = fold != f, fold == f
    for k in SZ:
        mt, me = tr & (NQ == k), te & (NQ == k)
        best = min(grid, key=lambda c: -np.log(np.maximum(post(A[mt] + c * x[mt][:, None] * lev[None, :])[np.arange(mt.sum()), L[mt]], 1e-300)).mean())
        cs.append((k, best))
        out[me] = sc(A[me] + best * x[me][:, None] * lev[None, :], L[me])
cs = np.array(cs)
print('tilt c per size (mean over folds):', {k: round(float(cs[cs[:, 0] == k, 1].mean()), 2) for k in SZ}, '(c > 0: more last moves -> higher level)')
d = out - base
print('A alone: %.4f -> %.4f with the cross-fitted tilt | paired %+.4f +- %.4f' % (base.mean(), out.mean(), d.mean(), d.std() / np.sqrt(len(d))))
for lo, hi in ((5, 9), (10, 19), (20, 39), (40, 79), (80, 10**9)):
    m = (M >= lo) & (M <= hi)
    print('   file %3d-%-5s: %+.4f +- %.4f' % (lo, hi if hi < 10**8 else '+', d[m].mean(), d[m].std() / np.sqrt(m.sum())))
for k in SZ:
    m = NQ == k
    print('   n = %2d: %+.4f +- %.4f | answers changed %.3f' % (k, d[m].mean(), d[m].std() / np.sqrt(m.sum()), (d[m] != 0).mean()))
np.savez(os.path.join(HERE, 'x15_winshare.npz'), share=share, hd1=hd1, black=black)
