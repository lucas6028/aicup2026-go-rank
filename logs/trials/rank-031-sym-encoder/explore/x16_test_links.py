"""Do two test questions ever hold the same player? Label-free on test; training labels are not read.

Question-level own-side style embedding = mean of the L2-normalised game embeddings (two encoders concatenated).
Test: all-players encoders (test players are never classes). Reference: leave-dev-out encoders on dev players (never
classes either): two disjoint same-colour draws of one player (same player, same colour), a black and a white draw of
one player (same player, other colour), and draws of different players.
Prints the nearest-neighbour cosine of every question and how many test questions have a neighbour above the
thresholds that separate same-player pairs from different-player pairs on dev."""
import os, sys
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid
import pandas as pd

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

def qemb(runs, name, groups):
    out = []
    for run in runs:
        e = np.load(os.path.join('data', 'sid', run, name), mmap_mode='r')
        out.append(unit(np.stack([unit(np.asarray(e[r], dtype=np.float32)).mean(0) for r in groups])))
    return unit(np.concatenate(out, 1))

rng = np.random.default_rng(0)
# ---- reference on dev players, leave-dev-out encoders
g, _ = oppid.load_train()
part = g['part'].to_numpy() if 'part' in g else None
print('train columns:', list(g.columns)[:20])
pid, players = g['player_id'].factorize(); is_b = (g['color'] == 'B').to_numpy(); hdv = g['hd'].to_numpy()
cls = set(open('data/sid/sid_xdev_d20_sym/classes.txt', encoding='utf8').read().split())
out_cls = np.array([p not in cls for p in players])
print('players %d | not classes of the leave-dev-out encoder %d' % (len(players), out_cls.sum()))
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
SZ = (5, 10, 15, 20)
G1, G2, G3, P1, P3 = [], [], [], [], []           # draw 1, a disjoint same-colour draw, an other-colour draw
for T in np.where(out_cls)[0]:
    gt = order[s0[T]:s1[T]]; gt = gt[hdv[gt] <= 1]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    a, b = (gb, gw) if len(gb) >= len(gw) else (gw, gb)
    if len(a) < 10: continue
    n1 = int(rng.choice([s for s in SZ if 2 * s <= len(a)])); n2 = int(rng.choice([s for s in SZ if s <= len(a) - n1]))
    perm = rng.permutation(a)
    G1.append(np.sort(perm[:n1])); G2.append(np.sort(perm[n1:n1 + n2])); P1.append(T)
    if len(b) >= 5:
        n3 = int(rng.choice([s for s in SZ if s <= len(b)])); G3.append(np.sort(rng.choice(b, n3, replace=False))); P3.append(len(G1) - 1)
XR = ['sid_xdev_d20_sym', 'sid_xdev_w192_sym']
E1, E2, E3 = qemb(XR, 'emb_train_own.npy', G1), qemb(XR, 'emb_train_own.npy', G2), qemb(XR, 'emb_train_own.npy', G3)
same = (E1 * E2).sum(1); cross = (E1[P3] * E3).sum(1)
S = E1 @ E2.T; np.fill_diagonal(S, -1); diff_nn = S.max(1)
S3 = E1 @ E3.T; S3[P3, np.arange(len(P3))] = -1; diff_nn3 = S3.max(1)
q = lambda x: np.round(np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 3)
print('dev-side reference: %d players (%d with an other-colour draw)' % (len(G1), len(G3)))
print('  same player, same colour   cosine quantiles 1/5/25/50/75/95/99%:', q(same))
print('  same player, other colour  :', q(cross))
print('  nearest DIFFERENT player among %d draws (same-colour pool):' % len(G2), q(diff_nn))
print('  nearest DIFFERENT player (other-colour pool):', q(diff_nn3))
# rank of the true partner among all candidates
Sfull = E1 @ E2.T
print('  the true same-colour partner is the nearest of %d: %.3f | other colour: %.3f' % (
    len(G2), (Sfull.argmax(1) == np.arange(len(G1))).mean(), ((E1 @ E3.T)[P3].argmax(1) == np.arange(len(P3))).mean()))
# ---- test
t = oppid.load_test()[0] if isinstance(oppid.load_test(), tuple) else oppid.load_test()
tq, qn = t['question_id'].factorize()
groups = [np.where(tq == i)[0] for i in range(len(qn))]
TR = ['sid_all_d20_sym', 'sid_all_w192_sym']
n_emb = np.load('data/sid/%s/emb_test_own.npy' % TR[0], mmap_mode='r').shape[0]
assert n_emb == len(t), (n_emb, len(t))
ET = qemb(TR, 'emb_test_own.npy', groups)
ST = ET @ ET.T; np.fill_diagonal(ST, -1)
nn = ST.max(1); arg = ST.argmax(1)
print('test: %d questions | nearest other question, cosine quantiles:' % len(qn), q(nn))
mutual = arg[arg] == np.arange(len(qn))
col = t.groupby(tq)['color'].first().to_numpy(); ng = np.array([len(x) for x in groups]); pub = np.array([s.startswith('pub') for s in qn])
for thr in (np.quantile(diff_nn, 0.99), np.quantile(diff_nn, 0.999), np.median(same), np.median(cross)):
    m = nn >= thr
    print('  threshold %.3f: %d test questions have a neighbour above it (%d mutual) | dev: same colour %.3f, other colour %.3f of true pairs above, %.4f of players with a different player above' % (
        thr, m.sum(), (m & mutual).sum(), (same >= thr).mean(), (cross >= thr).mean(), (diff_nn >= thr).mean()))
top = np.argsort(-nn)[:30]
print('top test pairs: question, neighbour, cosine, colours, sizes, mutual')
for i in top:
    print('  %s %s %.3f %s%s %2d %2d %s' % (qn[i], qn[arg[i]], nn[i], col[i], col[arg[i]], ng[i], ng[arg[i]], 'mutual' if mutual[i] else ''))
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'x16_test_links.npz'), nn=nn, arg=arg, qn=qn.to_numpy().astype('U16'), same=same, cross=cross, diff_nn=diff_nn)
