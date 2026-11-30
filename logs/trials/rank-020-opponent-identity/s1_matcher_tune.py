"""Step 1: tune the matcher on IDENTITY only (no rank label is read), inside the gallery players.

Gallery = train_v2 minus calib. 10% of their target-side games are held out as queries.
Metric: top-1 identification of the true player among all gallery profiles of that colour, and mean
log-posterior of the true player at the best temperature (a proper score for the later weighting).
"""
import sys, os, time, itertools
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
import oppid

t0 = time.time()
g, mv = oppid.load_train()
sp_ = oppid.split_players()
part = g['player_id'].map(sp_).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
rng = np.random.default_rng(20)
gal = part == 'gallery'
held = gal & (rng.random(len(g)) < 0.10)
NQ = 6000
print('gallery games', gal.sum(), 'held', held.sum(), flush=True)

configs = [dict(K=20, mu=3.0, w=(1, 1, 1, 1))]
if len(sys.argv) > 1 and sys.argv[1] == 'grid':
    configs = [dict(K=K, mu=mu, w=w) for K in (12, 20, 30) for mu in (1.0, 3.0, 10.0) for w in [(1, 1, 1, 1)]]
    configs += [dict(K=20, mu=3.0, w=w) for w in [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), (1, 0, 1, 1), (1, 1, 1, 0), (1, 1, 0, 1), (2, 1, 2, 2)]]
tok_cache = {}
for cf in configs:
    K = cf['K']
    if K not in tok_cache:
        tok_cache.clear(); tok_cache[K] = oppid.Tokens(mv, g['start'].to_numpy(), K=K)
    T = tok_cache[K]
    out = []
    for black in (True, False):
        rows = np.where(gal & ~held & (is_b == black))[0]
        tk = T.side(rows, black)
        C = oppid.count_matrix(tk, pid[rows], len(players), T.V)
        n_sides = np.bincount(pid[rows], minlength=len(players))
        bg = np.asarray(C.sum(0)).ravel()
        M = oppid.Matcher(T, C, n_sides, bg, mu=cf['mu'], weights=cf['w'])
        ok = n_sides >= 5
        q = np.where(held & (is_b == black) & ok[pid])[0]
        q = rng.choice(q, NQ, replace=False)
        hit, lp = [], {b: [] for b in (0.15, 0.25, 0.4, 0.6, 1.0)}
        for s in range(0, NQ, 1000):
            S = M.scores(T.side(q[s:s + 1000], black))
            S[:, ~ok] = -1e9
            hit.append(S.argmax(1) == pid[q[s:s + 1000]])
            for b in lp:
                Z = b * S; Z -= Z.max(1, keepdims=True)
                lp[b].append(Z[np.arange(len(Z)), pid[q[s:s + 1000]]] - np.log(np.exp(Z).sum(1)))
        out.append((np.concatenate(hit).mean(), {b: np.concatenate(v).mean() for b, v in lp.items()}, ok.sum()))
    best = {c: max(o[1].items(), key=lambda kv: kv[1]) for c, o in zip('BW', out)}
    print(f"K={K:2d} mu={cf['mu']:4.1f} w={cf['w']} | top1 B {out[0][0]:.4f} W {out[1][0]:.4f} | best beta/logpost B {best['B'][0]}/{best['B'][1]:.3f} W {best['W'][0]}/{best['W'][1]:.3f}"
          f" | profiles B {out[0][2]} W {out[1][2]} | {time.time() - t0:.0f}s", flush=True)
