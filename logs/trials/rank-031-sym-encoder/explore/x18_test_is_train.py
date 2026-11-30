"""Is a test question's player one of the labelled training players (other games of the same person, held in a
training file)? Label-free on test; identity only.

Test question embedding (all-players encoder, 20 x 128, mean of unit own-side game embeddings) against the prototype
of every labelled player and colour (mean of unit own-side embeddings of his training games).
Controls with the same encoder: (+) held-out games of class players (val_gids, never trained on), grouped into
5-20 game questions of one colour; with the leave-dev-out encoder: (-) dev players' draws, who are no class."""
import os, sys
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize(); is_b = (g['color'] == 'B').to_numpy(); hdv = g['hd'].to_numpy()
key = pid * 2 + is_b
rng = np.random.default_rng(0)
SZ = (5, 10, 15, 20)
q = lambda x: np.round(np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 3)

class Cat:
    def __init__(self, runs, name):
        self.m = [np.load('data/sid/%s/%s' % (r, name), mmap_mode='r') for r in runs]
        self.shape = (self.m[0].shape[0], sum(x.shape[1] for x in self.m))
    def __getitem__(self, i):
        return np.concatenate([unit(np.asarray(x[i], np.float32)) for x in self.m], -1)

def protos(runs, exclude):
    e = Cat(runs, 'emb_train_own.npy')
    cls = set(open('data/sid/%s/classes.txt' % runs[0], encoding='utf8').read().split())
    incls = np.array([p in cls for p in players])
    S = np.zeros((len(players) * 2, e.shape[1]), np.float64); C = np.zeros(len(players) * 2)
    keep = np.ones(N, bool); keep[exclude] = False
    for a in range(0, N, 100000):
        b = min(N, a + 100000); m = keep[a:b] & incls[pid[a:b]]
        x = unit(e[slice(a, b)])[m]
        np.add.at(S, key[a:b][m], x); np.add.at(C, key[a:b][m], 1)
    ok = C >= 5
    return e, unit(S[ok]).astype(np.float32), np.flatnonzero(ok), incls

def qe(e, groups):
    return unit(np.stack([unit(e[np.sort(r)]).mean(0) for r in groups]))

def report(tag, E, colb, P, pk, own_key=None):
    S = E @ P.T
    same_col = (pk % 2)[None, :] == colb[:, None].astype(int)
    S = np.where(same_col, S, -1)
    best = S.max(1); arg = S.argmax(1); srt = np.sort(S, 1); gap = srt[:, -1] - srt[:, -2]
    line = '%-44s n %4d | best prototype cosine %s | gap to second: median %.3f, 95%% %.3f' % (tag, len(E), q(best), np.median(gap), np.quantile(gap, 0.95))
    if own_key is not None:
        line += ' | own prototype is the best: %.3f' % (pk[arg] == own_key).mean()
    print(line, flush=True)
    return best, gap, pk[arg]

# ---- all-players encoder: test and the positive control
run = ['sid_all_d20_sym', 'sid_all_w192_sym']
vg = np.load('data/sid/%s/val_gids.npy' % run[0])
e, P, pk, _ = protos(run, vg)
print('%s: prototypes %d (player x colour with >= 5 training games)' % (run, len(P)), flush=True)
t = oppid.load_test()[0]; tq, qn = t['question_id'].factorize(); groups = [np.where(tq == i)[0] for i in range(len(qn))]
col = (t.groupby(tq)['color'].first().to_numpy() == 'B')
et = Cat(run, 'emb_test_own.npy')
bt, gt_, kt = report('TEST questions', qe(et, groups), col, P, pk)
# positive control: held-out games of class players, grouped by player x colour
kv = key[vg]; o = np.argsort(kv, kind='stable'); kvs = kv[o]; st = np.flatnonzero(np.r_[True, kvs[1:] != kvs[:-1]]); en = np.r_[st[1:], len(kvs)]
G, K = [], []
for a, b in zip(st, en):
    if b - a >= 5 and np.isin(kvs[a], pk):
        n = int(rng.choice([s for s in SZ if s <= b - a])); G.append(rng.choice(vg[o[a:b]], n, replace=False)); K.append(kvs[a])
K = np.array(K)
bp, gp, _k = report('(+) held-out games of class players', qe(e, G), (K % 2).astype(bool), P, pk, K)
# ---- leave-dev-out encoder: negative control (dev players are no class)
run = ['sid_xdev_d20_sym', 'sid_xdev_w192_sym']
e2, P2, pk2, incls2 = protos(run, np.load('data/sid/%s/val_gids.npy' % run[0]))
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
G, Cb = [], []
for T in np.where(~incls2)[0]:
    gt = order[s0[T]:s1[T]]; gt = gt[hdv[gt] <= 1]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    a = gb if len(gb) >= len(gw) else gw
    if len(a) < 5: continue
    G.append(rng.choice(a, int(rng.choice([s for s in SZ if s <= len(a)])), replace=False)); Cb.append(len(gb) >= len(gw))
TN = [pid[x[0]] for x in G]
bn, gn, kn = report('(-) players the encoder never saw', qe(e2, G), np.array(Cb), P2, pk2)
for thr in (np.quantile(bn, 0.99), np.quantile(bp, 0.25), np.quantile(bp, 0.5)):
    print('threshold %.3f: test above %.3f | (+) above %.3f | (-) above %.3f' % (thr, (bt >= thr).mean(), (bp >= thr).mean(), (bn >= thr).mean()))
gthr = np.quantile(gn, 0.99)
print('gap threshold %.3f (99%% of (-)): test above %.3f | (+) above %.3f' % (gthr, (gt_ >= gthr).mean(), (gp >= gthr).mean()))
plevel = np.zeros(len(players), int); plevel[pid] = g['y'].to_numpy()
print('(-) control: level of the best prototype equals the true level %.3f, within one %.3f | at gap >= %.3f: n %d, equal %.3f' % (
    (plevel[kn // 2] == plevel[TN]).mean(), (np.abs(plevel[kn // 2] - plevel[TN]) <= 1).mean(), gthr, (gn >= gthr).sum(), (plevel[kn // 2] == plevel[TN])[gn >= gthr].mean() if (gn >= gthr).any() else float('nan')))
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'x18_test_match.npz'), qn=qn.to_numpy().astype('U16'), best=bt, gap=gt_, level=plevel[kt // 2], player=kt // 2, gthr=gthr, gn=gn, bn=bn, gp=gp, bp=bp)
