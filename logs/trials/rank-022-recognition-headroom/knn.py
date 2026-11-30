"""Identity only, no rank label, no dev/holdout/test data: can instance-level matching (nearest training GAMES of a
candidate) add to the rank-020 class-level matcher (cosine classifier row + NB openings)?
Queries: the run1 encoder's 28,045 held-out games (own side, player known, gallery players only).
Usage: python -I -X utf8 knn.py <Task2_Project dir> <out_json>
"""
import sys, json, time, zlib
import numpy as np, pandas as pd, torch

root, out_json = sys.argv[1], sys.argv[2]
t0 = time.time()
RUN = f'{root}/data/sid/run1'
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
g = pd.read_csv(f'{root}/data/train_games.csv', usecols=['gid', 'player_id', 'color'])
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(f'{RUN}/classes.txt', encoding='utf-8-sig') if l.strip()]
cls_pid = pd.Index(players).get_indexer(classes)
assert (cls_pid >= 0).all()
NC = len(classes)
cls_of_pid = np.full(len(players), -1); cls_of_pid[cls_pid] = np.arange(NC)
own = np.load(f'{RUN}/emb_train_own.npy', mmap_mode='r')
tr = np.sort(np.load(f'{RUN}/train_gids.npy')); va = np.load(f'{RUN}/val_gids.npy')
lab = np.load(f'{root}/data/oppid/nnwc_sim_lab_val.npz'); nb = np.load(f'{root}/data/oppid/nb_val.npz')
rows = lab['rows']
assert (rows == nb['rows']).all() and set(rows.tolist()) == set(va.tolist()) and not (set(tr.tolist()) & set(va.tolist()))
truth = cls_of_pid[pid[rows]]
assert (truth >= 0).all()
cand = cls_of_pid[lab['idx']]                      # [n, 50] class of each encoder candidate
nn = lab['val'].astype(np.float64)                 # encoder score = 24 * cosine to the class row
nbs = np.take_along_axis(nb['score'].astype(np.float64), cand, 1)
tc = cls_of_pid[pid[tr]]
assert (tc >= 0).all()
n_tr = np.bincount(tc, minlength=NC)               # training games per class
col = (g.color.values == 'B')
print('queries', len(rows), 'training games', len(tr), 'classes', NC, 'device', dev, flush=True)

G = torch.as_tensor(np.asarray(own[tr], np.float32), device=dev)
tcl = torch.as_tensor(tc, device=dev)
same_col = torch.as_tensor(col[tr], device=dev)
Q = np.asarray(own[np.sort(rows)], np.float32)[np.argsort(np.argsort(rows))]
qcol = col[rows]
TAUS = (24.0, 48.0)
kmax = np.zeros((len(rows), 50), np.float32); kmax_sc = np.zeros((len(rows), 50), np.float32)
klse = {t: np.zeros((len(rows), 50), np.float32) for t in TAUS}
knn_top1 = np.zeros(len(rows), np.int64); knn_top50_hit = np.zeros(len(rows), bool)
B = 256
for s in range(0, len(rows), B):
    q = torch.as_tensor(Q[s:s + B], device=dev)
    sims = q @ G.t()                                               # [b, n_train]
    b = sims.shape[0]
    cmax = torch.full((b, NC), -2.0, device=dev).index_reduce_(1, tcl, sims, 'amax', include_self=True)
    ci = torch.as_tensor(cand[s:s + B], device=dev)
    kmax[s:s + B] = cmax.gather(1, ci).cpu().numpy()
    knn_top1[s:s + B] = cmax.argmax(1).cpu().numpy()
    t50 = cmax.topk(50, dim=1).indices
    knn_top50_hit[s:s + B] = (t50 == torch.as_tensor(truth[s:s + B], device=dev)[:, None]).any(1).cpu().numpy()
    # nearest game of the SAME colour as the query side only
    qc = torch.as_tensor(qcol[s:s + B], device=dev)
    sims_sc = sims.masked_fill(same_col[None, :] != qc[:, None], -2.0)
    cmax_sc = torch.full((b, NC), -2.0, device=dev).index_reduce_(1, tcl, sims_sc, 'amax', include_self=True)
    kmax_sc[s:s + B] = cmax_sc.gather(1, ci).cpu().numpy()
    del sims_sc, cmax_sc
    for t in TAUS:
        e = torch.exp(t * (sims - 1.0))
        acc = torch.zeros((b, NC), device=dev).index_add_(1, tcl, e)
        klse[t][s:s + B] = torch.log(acc.clamp_min(1e-30)).gather(1, ci).cpu().numpy()
        del e, acc
    if (s // B) % 20 == 0:
        print(f'  {s}/{len(rows)} {time.time() - t0:.0f}s', flush=True)
del G
hit = cand == truth[:, None]
cover = hit.any(1); pos = hit.argmax(1)
half = np.array([zlib.crc32(players[p].encode()) % 2 for p in pid[rows]])      # player-disjoint halves
A, Bm = half == 0, half == 1


def top1(s, m):
    return float(((s.argmax(1) == pos) & cover)[m].mean())


def logp(s, m, T=1.0):
    z = s / T; z = z - z.max(1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(np.where(cover, np.take_along_axis(lp, pos[:, None], 1)[:, 0], np.log(1e-4))[m].mean())


BETA = 0.0432
feats = {'kmax': 24.0 * kmax.astype(np.float64), 'kmax_samecolour': 24.0 * np.maximum(kmax_sc, -1).astype(np.float64),
         'klse24': klse[24.0].astype(np.float64), 'klse48': klse[48.0].astype(np.float64)}
logn = np.log(np.maximum(n_tr[cand], 1)).astype(np.float64)
feats['klse24_per_game'] = feats['klse24'] - logn
feats['klse48_per_game'] = feats['klse48'] - logn
for k, f in feats.items():
    print(f'   {k:18s} alone, among the 50 candidates: top-1 {float(((f.argmax(1) == pos) & cover).mean()):.4f}')
base = {'encoder': nn, 'encoder+NB': nn + BETA * nbs}
S = dict(queries=int(len(rows)), half_A=int(A.sum()), half_B=int(Bm.sum()), cover50=float(cover.mean()),
         knn_alone_top1=float((knn_top1 == truth).mean()), knn_top50=float(knn_top50_hit.mean()),
         union_cover=float((cover | knn_top50_hit).mean()), results=[])
print(f'truth in encoder top-50 {cover.mean():.4f} | nearest-game alone top-1 {S["knn_alone_top1"]:.4f}, its top-50 {S["knn_top50"]:.4f}, union of both top-50 {S["union_cover"]:.4f}')
W = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
best_cfg = {}
for bn, bs in base.items():
    print(f'{bn}: top-1 half A {top1(bs, A):.4f} | half B {top1(bs, Bm):.4f} | all {top1(bs, A | Bm):.4f}')
    S['results'].append(dict(base=bn, add='none', w=0.0, top1_A=top1(bs, A), top1_B=top1(bs, Bm)))
    for fn, f in feats.items():
        accA = [top1(bs + w * f, A) for w in W]
        w = W[int(np.argmax(accA))]
        r = dict(base=bn, add=fn, w=w, top1_A=max(accA), top1_B=top1(bs + w * f, Bm))
        S['results'].append(r)
        best_cfg[(bn, fn)] = w
        print(f'   + {fn:16s} w={w:<5} top-1 half A {r["top1_A"]:.4f} | half B (clean) {r["top1_B"]:.4f}  gain on B {r["top1_B"] - top1(bs, Bm):+.4f}')
# by size of the true player's training set, half B, best single addition on encoder+NB
bs = base['encoder+NB']
fn = max(feats, key=lambda k: max(top1(bs + w * feats[k], A) for w in W))
w = best_cfg[('encoder+NB', fn)]
S['best_add'] = fn; S['best_w'] = w
ntrue = n_tr[truth]
bins = [5, 20, 40, 80, 160, 400, 5000]
S['by_size'] = []
print(f'by training games of the true player (half B), encoder+NB vs + {fn} (w={w}):')
for i in range(len(bins) - 1):
    m = Bm & (ntrue >= bins[i]) & (ntrue < bins[i + 1])
    r = dict(lo=bins[i], hi=bins[i + 1], n=int(m.sum()), encoder=top1(nn, m), base=top1(bs, m), plus=top1(bs + w * feats[fn], m), cover=float(cover[m].mean()))
    S['by_size'].append(r)
    print(f'   [{bins[i]:4d},{bins[i+1]:5d}) n={r["n"]:5d} encoder {r["encoder"]:.3f} +NB {r["base"]:.3f} +{fn} {r["plus"]:.3f} | truth in top-50 {r["cover"]:.3f}')
# bootstrap SE over players for the clean gain
pl = pid[rows][Bm]; ok0 = ((bs.argmax(1) == pos) & cover)[Bm]; ok1 = (((bs + w * feats[fn]).argmax(1) == pos) & cover)[Bm]
up = np.unique(pl); rng = np.random.default_rng(0)
d = pd.DataFrame({'p': pl, 'd': ok1.astype(float) - ok0.astype(float)}).groupby('p').d.agg(['sum', 'size'])
gains = []
for _ in range(500):
    smp = d.iloc[rng.integers(0, len(d), len(d))]
    gains.append(smp['sum'].sum() / smp['size'].sum())
S['gain_B'] = float(ok1.mean() - ok0.mean()); S['gain_B_se'] = float(np.std(gains))
print(f'clean gain on half B: {S["gain_B"]:+.4f} ± {S["gain_B_se"]:.4f} (player bootstrap, {len(d)} players)')
json.dump(S, open(out_json, 'w'))
print('done', round(time.time() - t0), 's')
