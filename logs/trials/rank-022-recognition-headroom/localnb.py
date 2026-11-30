"""Identity only (no rank label; gallery players' own games only): does a whole-game "local response" profile add to
the rank-020 identifier (encoder + NB openings)?  Token = where the player answers relative to the move just before.
Profiles from the run1 encoder's training games, queries = its 28,045 held-out games, candidates = its top 50.
Usage: python -I -X utf8 localnb.py <Task2_Project dir> <out_json>
"""
import sys, json, time, zlib
import numpy as np, pandas as pd

root, out_json = sys.argv[1], sys.argv[2]
t0 = time.time()
RUN = f'{root}/data/sid/run1'
g = pd.read_csv(f'{root}/data/train_games.csv', usecols=['gid', 'player_id', 'color', 'n_moves', 'start'])
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(f'{RUN}/classes.txt', encoding='utf-8-sig') if l.strip()]
cls_pid = pd.Index(players).get_indexer(classes)
NC = len(classes)
cls_of_pid = np.full(len(players), -1); cls_of_pid[cls_pid] = np.arange(NC)
tr = np.sort(np.load(f'{RUN}/train_gids.npy'))
lab = np.load(f'{root}/data/oppid/nnwc_sim_lab_val.npz'); nb = np.load(f'{root}/data/oppid/nb_val.npz')
rows = lab['rows']
truth = cls_of_pid[pid[rows]]
cand = cls_of_pid[lab['idx']]
nn = lab['val'].astype(np.float64)
nbs = np.take_along_axis(nb['score'].astype(np.float64), cand, 1)
moves = np.load(f'{root}/data/train_moves.npy', mmap_mode='r')
start = g.start.values.astype(np.int64); nmv = g.n_moves.values.astype(np.int64); black = (g.color.values == 'B')
R = 5; NOFF = (2 * R + 1) ** 2 + 1          # offsets within +-5, plus "far"
V1 = NOFF * 5 * 3                            # x line of the own move (1..5+) x phase
V2 = NOFF * 3                                # offset to the player's own previous move x phase


def tokens(gids):
    """own-move tokens of the listed games: (game position in gids, token family 1, token family 2 or -1)."""
    gi, t1, t2 = [], [], []
    for k, gid in enumerate(gids):
        m = np.asarray(moves[start[gid]:start[gid] + nmv[gid]]).astype(np.int32)
        x, y = m % 19, m // 19
        o = 0 if black[gid] else 1
        i = np.arange(o if o >= 1 else 2, len(m), 2)              # own moves that have a move before them
        dx, dy = x[i] - x[i - 1], y[i] - y[i - 1]
        off = np.where((np.abs(dx) <= R) & (np.abs(dy) <= R), (dy + R) * (2 * R + 1) + dx + R, NOFF - 1)
        line = np.minimum(np.minimum(np.minimum(x[i], 18 - x[i]), np.minimum(y[i], 18 - y[i])), 4)
        ph = (i >= 60).astype(np.int32) + (i >= 160)
        a = (off * 5 + line) * 3 + ph
        j = i[i >= 2]
        dx2, dy2 = x[j] - x[j - 2], y[j] - y[j - 2]
        off2 = np.where((np.abs(dx2) <= R) & (np.abs(dy2) <= R), (dy2 + R) * (2 * R + 1) + dx2 + R, NOFF - 1)
        b = np.full(len(i), -1, np.int32); b[i >= 2] = off2 * 3 + ph[i >= 2]
        gi.append(np.full(len(i), k, np.int32)); t1.append(a.astype(np.int32)); t2.append(b)
    return np.concatenate(gi), np.concatenate(t1), np.concatenate(t2)


# class profiles from the encoder's training games
c1 = np.zeros(NC * V1, np.int64); c2 = np.zeros(NC * V2, np.int64)
CH = 20000
for s in range(0, len(tr), CH):
    gids = tr[s:s + CH]
    gi, a, b = tokens(gids)
    c = cls_of_pid[pid[gids]][gi].astype(np.int64)
    c1 += np.bincount(c * V1 + a, minlength=NC * V1)
    ok = b >= 0
    c2 += np.bincount(c[ok] * V2 + b[ok], minlength=NC * V2)
    if (s // CH) % 8 == 0:
        print(f'  profiles {s}/{len(tr)} {time.time() - t0:.0f}s', flush=True)
c1 = c1.reshape(NC, V1).astype(np.float64); c2 = c2.reshape(NC, V2).astype(np.float64)


def llr(c, alpha):
    pg = (c.sum(0) + 1.0) / (c.sum() + c.shape[1])
    p = (c + alpha * pg[None, :]) / (c.sum(1, keepdims=True) + alpha)
    return (np.log(p) - np.log(pg)[None, :]).astype(np.float32)


gi, a, b = tokens(rows)
goff = np.concatenate([[0], np.cumsum(np.bincount(gi, minlength=len(rows)))])
print('query tokens', len(a), 'per game', round(len(a) / len(rows), 1), f'{time.time() - t0:.0f}s', flush=True)
hit = cand == truth[:, None]; cover = hit.any(1); pos = hit.argmax(1)
half = np.array([zlib.crc32(players[p].encode()) % 2 for p in pid[rows]])
A, Bm = half == 0, half == 1


def top1(s, m):
    return float(((s.argmax(1) == pos) & cover)[m].mean())


S = dict(queries=int(len(rows)), results=[])
feats = {}
for alpha in (30.0, 100.0, 300.0):
    L1, L2 = llr(c1, alpha), llr(c2, alpha)
    f1 = np.zeros((len(rows), 50)); f2 = np.zeros((len(rows), 50))
    for q in range(len(rows)):
        ta = a[goff[q]:goff[q + 1]]; tb = b[goff[q]:goff[q + 1]]; tb = tb[tb >= 0]
        f1[q] = L1[cand[q]][:, ta].sum(1)
        f2[q] = L2[cand[q]][:, tb].sum(1)
    feats[f'reply_a{int(alpha)}'] = f1; feats[f'ownprev_a{int(alpha)}'] = f2
    print(f'alpha {alpha}: alone among the 50 candidates, top-1: reply-to-opponent {top1(f1, A | Bm):.4f}, relative-to-own-previous {top1(f2, A | Bm):.4f}, both {top1(f1 + f2, A | Bm):.4f}  {time.time() - t0:.0f}s', flush=True)

BETA = 0.0432
base = {'encoder': nn, 'encoder+NB': nn + BETA * nbs}
W = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]
best = None
for bn, bs in base.items():
    print(f'{bn}: top-1 half A {top1(bs, A):.4f} | half B {top1(bs, Bm):.4f}')
    S['results'].append(dict(base=bn, add='none', w=0.0, top1_A=top1(bs, A), top1_B=top1(bs, Bm)))
    for fn, f in list(feats.items()) + [(f'both_a{al}', feats[f'reply_a{al}'] + feats[f'ownprev_a{al}']) for al in (30, 100, 300)]:
        accA = [top1(bs + w * f, A) for w in W]
        w = W[int(np.argmax(accA))]
        r = dict(base=bn, add=fn, w=w, top1_A=max(accA), top1_B=top1(bs + w * f, Bm))
        S['results'].append(r)
        print(f'   + {fn:14s} w={w:<5} half A {r["top1_A"]:.4f} | half B (clean) {r["top1_B"]:.4f}  gain on B {r["top1_B"] - top1(bs, Bm):+.4f}')
        if bn == 'encoder+NB' and (best is None or r['top1_A'] > best[0]):
            best = (r['top1_A'], fn, w, f)
_, fn, w, f = best
bs = base['encoder+NB']
S['best_add'] = fn; S['best_w'] = w
n_tr = np.bincount(cls_of_pid[pid[tr]], minlength=NC); ntrue = n_tr[truth]
bins = [5, 20, 40, 80, 160, 400, 5000]; S['by_size'] = []
print(f'by training games of the true player (half B), encoder+NB vs + {fn} (w={w}):')
for i in range(len(bins) - 1):
    m = Bm & (ntrue >= bins[i]) & (ntrue < bins[i + 1])
    r = dict(lo=bins[i], hi=bins[i + 1], n=int(m.sum()), base=top1(bs, m), plus=top1(bs + w * f, m), cover=float(cover[m].mean()))
    S['by_size'].append(r)
    print(f'   [{bins[i]:4d},{bins[i+1]:5d}) n={r["n"]:5d} encoder+NB {r["base"]:.3f} -> {r["plus"]:.3f} | truth in top-50 {r["cover"]:.3f}')
pl = pid[rows][Bm]; ok0 = ((bs.argmax(1) == pos) & cover)[Bm]; ok1 = (((bs + w * f).argmax(1) == pos) & cover)[Bm]
d = pd.DataFrame({'p': pl, 'd': ok1.astype(float) - ok0.astype(float)}).groupby('p').d.agg(['sum', 'size'])
rng = np.random.default_rng(0); gains = []
for _ in range(500):
    smp = d.iloc[rng.integers(0, len(d), len(d))]
    gains.append(smp['sum'].sum() / smp['size'].sum())
S['base_B'] = float(ok0.mean()); S['plus_B'] = float(ok1.mean()); S['gain_B'] = float(ok1.mean() - ok0.mean()); S['gain_B_se'] = float(np.std(gains))
print(f'clean gain on half B: {S["base_B"]:.4f} -> {S["plus_B"]:.4f} = {S["gain_B"]:+.4f} ± {S["gain_B_se"]:.4f} (player bootstrap, {len(d)} players)')
json.dump(S, open(out_json, 'w'))
print('done', round(time.time() - t0), 's')
