"""Identity only. How well do run1 encoder embeddings recognise players the encoder never saw (dev players),
in the shape of the player-identification task: 100-game candidate profiles, 5-20 game one-colour queries?"""
import sys, json
import numpy as np, pandas as pd
root = sys.argv[1]
g = pd.read_csv(f'{root}/data/train_games.csv', usecols=['gid', 'player_id', 'color', 'hd'])
hd = pd.read_csv(f'{root}/data/train_hd.csv').hd.values
pv = pd.read_csv(f'{root}/data/players_v2.csv', usecols=['player_id', 'level', 'split'])
print(pv.split.value_counts().to_dict())
classes = set(l.strip() for l in open(f'{root}/data/sid/run1/classes.txt', encoding='utf-8-sig') if l.strip())
dev = pv[(pv.split == 'dev') & ~pv.player_id.isin(classes)].player_id.values
own = np.load(f'{root}/data/sid/run1/emb_train_own.npy', mmap_mode='r')
opp = np.load(f'{root}/data/sid/run1/emb_train_opp.npy', mmap_mode='r')
rng = np.random.default_rng(0)
gal = g[g.player_id.isin(classes)].gid.values
MU = np.asarray(opp[np.sort(rng.choice(gal, 50000, replace=False))], np.float32).mean(0)
unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
gd = g[g.player_id.isin(dev) & (hd <= 1)]
by = {p: d for p, d in gd.groupby('player_id')}
cands = [p for p, d in by.items() if len(d) >= 125]
print('dev players unseen by the encoder', len(dev), '| with >= 125 HD<=1 games (candidates)', len(cands))
res = {}
for rep in range(5):
    protos, queries = [], {5: [], 10: [], 20: []}
    for ci, p in enumerate(cands):
        d = by[p]
        gids = rng.permutation(d.gid.values)
        col = dict(zip(d.gid.values, d.color.values))
        rest = gids[100:]
        e = unit(np.asarray(own[np.sort(gids[:100])], np.float32) - MU)
        protos.append(e.mean(0))
        c = rng.choice(['B', 'W'])
        qg = np.array([x for x in rest if col[x] == c])
        for n in queries:
            if len(qg) >= n:
                q = unit(np.asarray(own[np.sort(qg[:n])], np.float32) - MU).mean(0)
                queries[n].append((ci, q))
    P = unit(np.stack(protos))
    for n, qs in queries.items():
        t = np.array([c for c, _ in qs]); Q = unit(np.stack([q for _, q in qs]))
        s = Q @ P.T
        rank = (s > s[np.arange(len(t)), t][:, None]).sum(1)
        res.setdefault(n, []).append((len(t), float((rank == 0).mean()), float((rank < 5).mean()), float(np.where(rank < 5, np.exp(-rank.astype(float)), 0).mean())))
for n, r in res.items():
    r = np.array(r)
    print(f'{n:2d}-game queries: n={int(r[:,0].mean())} candidates={len(cands)} top-1 {r[:,1].mean():.3f} (sd {r[:,1].std():.3f}) | top-5 {r[:,2].mean():.3f} | exp-decay score {r[:,3].mean():.3f}')
json.dump({str(k): np.array(v).mean(0).tolist() for k, v in res.items()} | {'candidates': len(cands)}, open('unseen.json', 'w'))
