"""Step 3: the conditional-context matcher (oppid.CondMatcher), tuned on IDENTITY only inside the gallery players.

Same protocol as s1: 10% of the gallery players' target-side games are held out as queries; no rank label is read.
Reports top-1 identification and the mean log-posterior of the true player at a few temperatures.
Usage: s3_cond_matcher_tune.py [K] [config-set]
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'src'))
import oppid

K = int(sys.argv[1]) if len(sys.argv) > 1 else 16
SET = sys.argv[2] if len(sys.argv) > 2 else 'base'
t0 = time.time()
g, mv = oppid.load_train()
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
rng = np.random.default_rng(20)
gal = part == 'gallery'
held = gal & (rng.random(len(g)) < 0.10)
NQ = 6000
first = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K + 2)
F = len(oppid.CFAMS)
if SET == 'base':
    configs = [dict(mu=3.0, w=(1,) * F, Kq=K)]
elif SET == 'fam':
    configs = [dict(mu=3.0, w=tuple(1.0 if i == j else 0.0 for i in range(F)), Kq=K) for j in range(F)]
    configs += [dict(mu=3.0, w=tuple(0.0 if i == j else 1.0 for i in range(F)), Kq=K) for j in range(F)]
elif SET == 'mu':
    configs = [dict(mu=m, w=(1,) * F, Kq=K) for m in (0.3, 1.0, 10.0)] + [dict(mu=3.0, w=(1,) * F, Kq=k) for k in (6, 8, 12) if k < K]
else:
    configs = [eval(SET)]
toks = {b: oppid.CondTokens([first], b, K=K) for b in (True, False)}
print('tokens built', round(time.time() - t0), 's; V =', toks[True].V, toks[False].V, flush=True)
for cf in configs:
    out = []
    for black in (True, False):
        T = toks[black]
        rows = np.where(gal & ~held & (is_b == black))[0]
        n_sides = np.bincount(pid[rows], minlength=len(players))
        M = oppid.CondMatcher(T, rows, pid[rows], len(players), mu=cf['mu'], weights=cf['w'], Kq=cf['Kq'])
        ok = n_sides >= 5
        q = np.where(held & (is_b == black) & ok[pid])[0]
        q = np.random.default_rng(5).choice(q, NQ, replace=False)
        hit, lp = [], {b: [] for b in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0)}
        for s in range(0, NQ, 1000):
            S = M.scores(q[s:s + 1000])
            S[:, ~ok] = -1e9
            hit.append(S.argmax(1) == pid[q[s:s + 1000]])
            for b in lp:
                Z = b * S; Z -= Z.max(1, keepdims=True)
                lp[b].append(Z[np.arange(len(Z)), pid[q[s:s + 1000]]] - np.log(np.exp(Z).sum(1)))
        out.append((np.concatenate(hit).mean(), {b: np.concatenate(v).mean() for b, v in lp.items()}, ok.sum()))
    best = {c: max(o[1].items(), key=lambda kv: kv[1]) for c, o in zip('BW', out)}
    print(f"K={K} Kq={cf['Kq']} mu={cf['mu']} w={cf['w']} | top1 B {out[0][0]:.4f} W {out[1][0]:.4f} | best beta/logpost B {best['B'][0]}/{best['B'][1]:.3f} W {best['W'][0]}/{best['W'][1]:.3f}"
          f" (uniform {-np.log(out[0][2]):.2f}) | {time.time() - t0:.0f}s", flush=True)
