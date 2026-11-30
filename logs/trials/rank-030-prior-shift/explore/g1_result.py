"""Does the game result (proxy: who made the last move), next to a recognised opponent's label, say anything about the
owner's label? Training labels + pool-B confident sides (all-players gallery). Analysis only."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
np.set_printoptions(linewidth=220, precision=3, suppress=True)
g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize(); y = g['y'].to_numpy(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy()
nm = g['n_moves'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hdv == 0, 0, np.where(hdv == 1, np.where(is_b, 1, 2), 3))
last = ((nm % 2 == 1) == is_b)            # owner made the last move
Pj = json.load(open(R+"logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json"))
lab = np.load(R+"data/oppid/all/ens_lab_poolB_e2dp.npz"); idx = lab['idx'][:, :12]; val = lab['val'][:, :12]
lg = Pj['a_ref'] * val.astype(np.float64); lg[~np.isfinite(lg)] = -1e30
mxv = np.maximum(lg.max(1), Pj['c0_ref']); e = np.exp(lg - mxv[:, None]); en = np.exp(Pj['c0_ref'] - mxv); Z = e.sum(1) + en
p = e / Z[:, None]
k = np.flatnonzero(p[:, 0] >= 0.8)
t = y[k]; m = plevel[idx[k, 0]]; d = np.clip(t - m, -3, 3); c = cond[k]; L = last[k]; n = nm[k]
lb = np.digitize(n, [150, 200, 250, 290])
print("confident sides:", len(k), "| overall owner-last share %.3f" % L.mean())
print("owner-last share by (owner level - opponent level), even games, all lengths:")
print("   d:", list(range(-3, 4)))
for cc, name in ((0, "HD0"), (1, "HD1 owner black"), (2, "HD1 owner white")):
    mm = c == cc
    print("   %-16s" % name, np.array([L[mm & (d == dd)].mean() for dd in range(-3, 4)]), "n", [int((mm & (d == dd)).sum()) for dd in range(-3, 4)])
print("HD0 by game length bucket (<150, 150-199, 200-249, 250-289, 290+):")
for b in range(5):
    mm = (c == 0) & (lb == b)
    print("   bucket %d (%6d sides)" % (b, mm.sum()), np.array([L[mm & (d == dd)].mean() for dd in range(-3, 4)]))
# information: mean log-likelihood ratio per confident side between the true owner level and the two neighbours
# table P(last | t - m, cond, length bucket), smoothed
tab = np.zeros((4, 5, 7, 2))
np.add.at(tab, (c, lb, d + 3, L.astype(int)), 1)
tab = (tab + 2.0) / (tab.sum(-1, keepdims=True) + 4.0)
for shift in (1, -1):
    dalt = np.clip(t + shift - m, -3, 3); ok = (t + shift >= 0) & (t + shift <= 9)
    llr = np.log(tab[c, lb, d + 3, L.astype(int)]) - np.log(tab[c, lb, dalt + 3, L.astype(int)])
    print("mean log-likelihood ratio (true level vs true %+d) per confident side: %.4f nats (in-sample table)" % (shift, llr[ok].mean()))
print("by level of the owner, HD0, d = -1 / 0 / +1:")
for l in range(10):
    mm = (c == 0) & (t == l)
    print("   %-3s" % LV[l], np.array([L[mm & (d == dd)].mean() if (mm & (d == dd)).sum() > 30 else np.nan for dd in (-1, 0, 1)]))
