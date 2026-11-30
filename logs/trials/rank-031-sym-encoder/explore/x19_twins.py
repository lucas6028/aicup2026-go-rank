"""Second accounts among the labelled players: how often do two labelled players share a style so closely that they
are one person, and do such pairs carry the SAME label, also when one file is small? Training labels only.

Prototype of a player x colour = mean of the unit own-side embeddings of his training games (two all-players
encoders, concatenated). For every prototype: the nearest prototype of ANOTHER player, same colour, and the gap to
the second nearest other player. (The encoders were trained to tell these players apart, so a pair that stays this
close is one style.) Saves the prototypes for later use."""
import os, sys
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid
HERE = os.path.dirname(os.path.abspath(__file__))

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

RUNS = (sys.argv[1].split(',') if len(sys.argv) > 1 else ['sid_all_d20_sym', 'sid_all_w192_sym'])
OUT = os.path.join(HERE, 'x19_protos_%s.npz' % RUNS[0].split('_')[1])
g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize(); is_b = (g['color'] == 'B').to_numpy(); y = g['y'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
key = pid * 2 + is_b
if not os.path.exists(OUT):
    cls = set(open('data/sid/%s/classes.txt' % RUNS[0], encoding='utf8').read().split())
    incls = np.array([p in cls for p in players])
    parts = []
    for r in RUNS:
        e = np.load('data/sid/%s/emb_train_own.npy' % r, mmap_mode='r')
        S = np.zeros((len(players) * 2, e.shape[1]), np.float64)
        for a in range(0, N, 50000):
            b = min(N, a + 50000); m = incls[pid[a:b]]
            np.add.at(S, key[a:b][m], unit(np.asarray(e[a:b], np.float32))[m])
        parts.append(S); print('summed', r, flush=True)
    C = np.bincount(key[incls[pid]], minlength=len(players) * 2)
    np.savez(OUT, S=np.concatenate(parts, 1).astype(np.float32), C=C, dims=np.array([p.shape[1] for p in parts]))
z = np.load(OUT); S, C, dims = z['S'], z['C'], z['dims']
ok = np.flatnonzero(C >= 5)
P = np.concatenate([unit(S[ok][:, :dims[0]]), unit(S[ok][:, dims[0]:])], 1) / np.sqrt(2)
pl = ok // 2; cb = ok % 2
print('prototypes %d (player x colour, >= 5 games)' % len(ok), flush=True)
best = np.zeros(len(ok)); second = np.zeros(len(ok)); arg = np.zeros(len(ok), int)
for a in range(0, len(ok), 2000):
    b = min(len(ok), a + 2000)
    M = P[a:b] @ P.T
    M[(cb[a:b, None] != cb[None, :]) | (pl[a:b, None] == pl[None, :])] = -1
    arg[a:b] = M.argmax(1); srt = np.partition(M, -2, axis=1); best[a:b] = srt[:, -1]; second[a:b] = srt[:, -2]
gap = best - second
mutual = arg[arg] == np.arange(len(ok))
eq = plevel[pl] == plevel[pl[arg]]; near = np.abs(plevel[pl] - plevel[pl[arg]]) <= 1
nmin = np.minimum(C[ok], C[ok][arg])
q = lambda x: np.round(np.quantile(x, [0.5, 0.9, 0.99, 0.999]), 3)
print('nearest other player: cosine 50/90/99/99.9%%: %s | gap: %s | level equal overall %.3f, within one %.3f' % (q(best), q(gap), eq.mean(), near.mean()), flush=True)
print('by gap to the second nearest (all prototypes):')
for lo, hi in ((0.30, 9), (0.20, 0.30), (0.15, 0.20), (0.10, 0.15), (0.07, 0.10), (0.05, 0.07), (0.03, 0.05), (0.0, 0.03)):
    m = (gap >= lo) & (gap < hi)
    if m.sum():
        print('  gap %.2f-%.2f: %5d | mutual %.3f | level equal %.3f, within one %.3f | median smaller file %d' % (lo, min(hi, 1), m.sum(), mutual[m].mean(), eq[m].mean(), near[m].mean(), np.median(nmin[m])))
print('pairs with gap >= 0.10, by the smaller file (games of that colour):')
for lo, hi in ((5, 9), (10, 19), (20, 39), (40, 79), (80, 10**9)):
    m = (gap >= 0.10) & (nmin >= lo) & (nmin <= hi)
    if m.sum():
        d = (plevel[pl] - plevel[pl[arg]])[m]
        print('  %3d-%-4s: %4d | level equal %.3f, within one %.3f | mean |difference| %.2f' % (lo, hi if hi < 10**8 else '+', m.sum(), eq[m].mean(), near[m].mean(), np.abs(d).mean()))
print('the same for the QUERY prototype small (its own file 5-19 games), whatever the size of the match:')
for glo in (0.07, 0.10, 0.15):
    m = (gap >= glo) & (C[ok] < 20)
    print('  gap >= %.2f: %4d | level equal %.3f, within one %.3f' % (glo, m.sum(), eq[m].mean() if m.sum() else np.nan, near[m].mean() if m.sum() else np.nan))
np.savez(os.path.join(HERE, 'x19_twins_%s.npz' % RUNS[0].split('_')[1]), pl=pl, cb=cb, arg=arg, best=best, gap=gap)
