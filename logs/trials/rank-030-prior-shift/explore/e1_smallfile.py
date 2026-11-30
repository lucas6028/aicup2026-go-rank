"""E1: direction-A evidence (pool-B ens probabilities, personal profiles with the target's own contributions removed)
for one test-like question per labelled player, all 8007 players, by file-size bucket.
E2: K-fold (by player) level probe on the own-side style embeddings as a label-honest strength proxy.
Analysis only; reads training labels."""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
np.set_printoptions(linewidth=220, precision=3, suppress=True)
HERE = os.path.dirname(os.path.abspath(__file__))
g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize(); y = g['y'].to_numpy(); hdv = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hdv == 0, 0, np.where(hdv == 1, np.where(is_b, 1, 2), 3)); FLIP = np.array([0, 2, 1, 3])
Pj = json.load(open(R+"logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json")); rho = np.array(Pj['rho'])
fit = json.load(open(R+"logs/trials/rank-024-loo-gallery-fpp/fit_e2dp.json")); kappa = fit['pp']['kappa']; thr = fit['pp']['thr']
lab = np.load(R+"data/oppid/all/ens_lab_poolB_e2dp.npz"); rows = lab['rows']; idx = lab['idx'][:, :12]; val = lab['val'][:, :12]
assert (rows == np.arange(N)).all(), "pool B of config all should be every training game"
lg = Pj['a_ref'] * val.astype(np.float64); lg[~np.isfinite(lg)] = -1e30
mxv = np.maximum(lg.max(1), Pj['c0_ref']); e = np.exp(lg - mxv[:, None]); en = np.exp(Pj['c0_ref'] - mxv); Z = e.sum(1) + en
p = e / Z[:, None]; pn = en / Z
print("pool-B sides: share top p>0.5 %.3f, >=0.8 %.3f, mean P(nobody) %.3f" % ((p[:, 0] > .5).mean(), (p[:, 0] >= .8).mean(), pn.mean()))
# personal profile tables (as idpipe.pp_tables)
k = p[:, 0] >= thr; rk = rows[k]; who = idx[k, 0]; w = p[k, 0]; owner = pid[rk]
Npp = np.zeros((len(players), 4, 10))
np.add.at(Npp, (owner, cond[rk], plevel[who]), w); np.add.at(Npp, (who, FLIP[cond[rk]], plevel[owner]), w)
Pm = Npp.sum(0) + 0.5; Pm /= Pm.sum(1, keepdims=True); tab = rho * Pm[:, None, :]; tab = tab / tab.sum(2, keepdims=True)
emp = np.zeros((4, 10, 10)); np.add.at(emp, (np.repeat(np.arange(4), len(players)), np.tile(plevel, 4)), Npp.transpose(1, 0, 2).reshape(-1, 10))
pi0 = (emp + 5.0 * tab) / (emp.sum(2, keepdims=True) + 5.0)
conf_w = np.zeros(N); conf_w[rk] = w; conf_who = np.full(N, -1); conf_who[rk] = who
games_of = {}
for i in range(N): games_of.setdefault(pid[i], []).append(i)
games_of = {a: np.array(b) for a, b in games_of.items()}


def game_ev(r, T, use_pp=True):
    """log evidence [len(r), 10] for games r of target T; the target's own confident sides are taken out of every candidate's profile"""
    c = cond[r]; cf = FLIP[c]; ii = idx[r]; lev = plevel[ii]
    base = np.stack([rho.ravel()[c[:, None]*100 + lev + 10*t] for t in range(10)], 2)
    if not use_pp:
        return np.log(pn[r][:, None] + (p[r][..., None] * base).sum(1))
    Ng = Npp[ii, cf[:, None]].copy()                         # [n, M, 10]
    own = games_of[T]; own = own[conf_who[own] >= 0]         # every confident side in T's file added w to N[who, FLIP[cond], level_T]
    for G, fc, ww in zip(conf_who[own], FLIP[cond[own]], conf_w[own]):
        m = (ii == G) & (cf[:, None] == fc)
        Ng[m, plevel[T]] -= ww
    Ng = np.maximum(Ng, 0)
    p0 = pi0[cf[:, None], lev]
    rr = (Ng + kappa * p0) / ((Ng.sum(2)[..., None] + kappa) * p0)
    return np.log(pn[r][:, None] + (p[r][..., None] * base * rr).sum(1))


# ---- questions: one per player with >= 5 HD<=1 games of a colour; colour = majority; size = uniform over feasible sizes
rng = np.random.default_rng(7)
ok = hdv <= 1
Q = []
for T in range(len(players)):
    gt = games_of[T]; gt = gt[ok[gt]]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    m = max(len(gb), len(gw))
    if m < 5:
        continue
    col = gb if len(gb) > len(gw) else (gw if len(gw) > len(gb) else (gb if rng.integers(2) else gw))
    n = int(rng.choice([s for s in SZ if s <= m]))
    Q.append((T, m, n, np.sort(rng.choice(col, n, replace=False))))
print("questions:", len(Q), flush=True)
# ---- E2: K-fold level probe on own-side embeddings (sid_all_d20), folds by player
PROBE = os.path.join(HERE, "probe_logp.npy")
fold = rng.integers(0, 5, len(players))
if os.path.exists(PROBE):
    probe = np.load(PROBE)
else:
    emb = np.load(R+"data/sid/sid_all_d20/emb_train_own.npy", mmap_mode="r")
    probe = np.zeros((N, 10), np.float32)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.as_tensor(np.asarray(emb, np.float32)); Y = torch.as_tensor(y)
    for f in range(5):
        tr = np.flatnonzero(ok & (fold[pid] != f)); te = np.flatnonzero(fold[pid] == f)
        torch.manual_seed(f)
        net = torch.nn.Sequential(torch.nn.Linear(256, 512), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(512, 10)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        for ep in range(4):
            perm = torch.as_tensor(rng.permutation(tr))
            for b in range(0, len(perm), 2048):
                bi = perm[b:b+2048]; xb = X[bi].to(dev); yb = Y[bi].to(dev)
                loss = torch.nn.functional.cross_entropy(net(xb), yb, label_smoothing=0.1); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            for b in range(0, len(te), 8192):
                bi = te[b:b+8192]; probe[bi] = torch.log_softmax(net(X[torch.as_tensor(bi)].to(dev)), 1).cpu().numpy()
        print("probe fold %d: held-out players per-game acc %.4f" % (f, (probe[te].argmax(1) == y[te]).mean()), flush=True)
    np.save(PROBE, probe)
# ---- evidence and scores
rec = []
for T, m, n, r in Q:
    rec.append((T, plevel[T], m, n, game_ev(r, T).sum(0), game_ev(r, T, use_pp=False).sum(0), probe[r].astype(np.float64).sum(0), (p[r, 0] > 0.5).mean(), pn[r].mean()))
T_, L_, M_, N_ = (np.array([x[i] for x in rec]) for i in range(4))
LA = np.stack([x[4] for x in rec]); LA0 = np.stack([x[5] for x in rec]); LP = np.stack([x[6] for x in rec]); REC = np.array([x[7] for x in rec]); PN = np.array([x[8] for x in rec])
np.savez(os.path.join(HERE, "e1_questions.npz"), T=T_, L=L_, M=M_, N=N_, LA=LA, LA0=LA0, LP=LP, REC=REC, PN=PN, players=np.asarray(players, dtype=str))
bins = [(5, 10), (10, 15), (15, 20), (20, 40), (40, 80), (80, 100000)]


def sc(lgt):
    return score(decode(lgt), L_)


def lev_bal(x, m):   # mean over levels of the per-level mean (levels with >= 5 players)
    return np.mean([x[m & (L_ == l)].mean() for l in range(10) if (m & (L_ == l)).sum() >= 5])


# probe temperature: chosen on big-file players only (>= 20), by level-balanced score
big = M_ >= 20
TP = max((lev_bal(sc(LP*t), big), t) for t in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0))[1]
TPA = max((lev_bal(sc(LP*t + LA), big), t) for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0))[1]
print("probe weight alone (irrelevant for argmax-like decode) %.2f, probe weight next to A %.2f (chosen on files >= 20)" % (TP, TPA))
print("\nbucket (max same-colour games) | players | recognised share | plain mean / level-balanced mean of: A (profiles), A (no profiles), probe, probe x A")
for lo, hi in bins:
    m = (M_ >= lo) & (M_ < hi)
    row = "  [%3d,%6d) %5d  rec %.3f |" % (lo, hi, m.sum(), REC[m].mean())
    for name, lgt in (("A", LA), ("A0", LA0), ("probe", LP*TP), ("probe x A", LP*TPA + LA)):
        s = sc(lgt); row += " %s %.3f / %.3f |" % (name, s[m].mean(), lev_bal(s, m))
    print(row)
print("\nby question size within buckets (A alone, probe alone, probe x A; plain mean; players):")
for lo, hi in bins:
    m = (M_ >= lo) & (M_ < hi)
    print("  [%3d,%6d)" % (lo, hi), " ".join("n=%d: %.3f %.3f %.3f (%d)" % (n, sc(LA)[m & (N_ == n)].mean(), sc(LP*TP)[m & (N_ == n)].mean(), sc(LP*TPA + LA)[m & (N_ == n)].mean(), (m & (N_ == n)).sum()) for n in SZ if (m & (N_ == n)).sum() > 0))
print("\nper level, small files (<20) vs big files (>=20): players, A alone, probe alone, probe x A")
for l in range(10):
    ms = (M_ < 20) & (L_ == l); mb = (M_ >= 20) & (L_ == l)
    f3 = lambda mm: tuple((sc(x)[mm].mean() if mm.sum() else float('nan')) for x in (LA, LP*TP, LP*TPA + LA))
    print("  %-3s small %4d: %.3f %.3f %.3f | big %4d: %.3f %.3f %.3f" % ((LV[l], ms.sum()) + f3(ms) + (mb.sum(),) + f3(mb)))
print("\nmean predicted level minus true level (expected level under the posterior), small vs big, per level: A | probe")
def explev(lgt):
    return np.exp(lsm(lgt)) @ np.arange(10)
for l in range(10):
    ms = (M_ < 20) & (L_ == l); mb = (M_ >= 20) & (L_ == l)
    print("  %-3s small %4d: A %+.2f probe %+.2f | big: A %+.2f probe %+.2f" % (LV[l], ms.sum(), (explev(LA)[ms] - l).mean() if ms.sum() else float('nan'), (explev(LP*TP)[ms] - l).mean() if ms.sum() else float('nan'), (explev(LA)[mb] - l).mean(), (explev(LP*TP)[mb] - l).mean()))
