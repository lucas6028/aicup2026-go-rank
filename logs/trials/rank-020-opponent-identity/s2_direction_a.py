"""Step 2 (direction A): recognise the OPPONENT of a game as a labelled gallery player, read that player's level.

Gallery = train_v2 minus calib (profiles from their target-side games only).
  fit   : 60k gallery games (target in the gallery, own profile masked). Chooses beta / pi0 and the pairing
          kernel K(opponent level | target level, HD x colour) on gallery players only.
  calib : the 11,490 calib-pool games; question evidence LL_A[t] = sum_g log sum_l K(l | t) P(l | side_g) / prior(l),
          scored alone on the 200 calib draws. Calib labels are only read to score.
Outputs: data/oppid/a_top_{fit,calib}.npz (top-50 matches per query side), a_params.npz
"""
import sys, os, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

OUT = os.path.join(oppid.DATA, 'oppid'); os.makedirs(OUT, exist_ok=True)
K_OPEN, MU, TOPM = 20, 3.0, 50
t0 = time.time()
g, mv = oppid.load_train()
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
y = g['y'].to_numpy(); hd = g['hd'].to_numpy()
pid, players = g['player_id'].factorize()
plevel = np.zeros(len(players), int); plevel[pid] = y
gal = part == 'gallery'
T = oppid.Tokens(mv, g['start'].to_numpy(), K=K_OPEN)
prior = np.bincount(plevel[np.unique(pid[gal])], minlength=10).astype(float); prior /= prior.sum()   # gallery players per level


def build(black):
    rows = np.where(gal & (is_b == black))[0]
    C = oppid.count_matrix(T.side(rows, black), pid[rows], len(players), T.V)
    ns = np.bincount(pid[rows], minlength=len(players))
    return oppid.Matcher(T, C, ns, np.asarray(C.sum(0)).ravel(), mu=MU), ns >= 3


def match(rows, tag):
    """Opponent side of games `rows` vs gallery profiles of the opponent's colour; the target's profile is masked."""
    path = os.path.join(OUT, f'a_top_{tag}.npz')
    if os.path.exists(path):
        z = np.load(path); return {k: z[k] for k in z.files}
    idx = np.zeros((len(rows), TOPM), np.int32); val = np.zeros((len(rows), TOPM), np.float32)
    mu_ = np.zeros(len(rows), np.float32); sd_ = np.zeros(len(rows), np.float32); cnt = np.zeros(len(rows), np.int32)
    for black in (True, False):                       # colour of the OPPONENT side
        M, ok = build(black)
        sel = np.where(is_b[rows] != black)[0]
        for s in range(0, len(sel), 1000):
            ii = sel[s:s + 1000]; r = rows[ii]
            S = M.scores(T.side(r, black))
            S[:, ~ok] = -np.inf
            S[np.arange(len(r)), pid[r]] = -np.inf     # the opponent is not the target
            fin = np.isfinite(S)
            Sz = np.where(fin, S, 0)
            cnt[ii] = fin.sum(1); mu_[ii] = Sz.sum(1) / cnt[ii]
            sd_[ii] = np.sqrt(np.maximum((Sz ** 2).sum(1) / cnt[ii] - mu_[ii] ** 2, 1e-9))
            idx[ii], val[ii] = oppid.topk(S, TOPM)
        print(tag, 'opp colour', 'B' if black else 'W', len(sel), 'queries', round(time.time() - t0), 's', flush=True)
    out = dict(rows=rows, idx=idx, val=val, mu=mu_, sd=sd_, cnt=cnt)
    np.savez(path, **out)
    return out


def level_post(m, beta, pi0):
    """P(opponent level | side) [N,10]: softmax over gallery profiles (uniform prior) plus an 'unknown player' option
    with odds pi0 at score 0; unknown players and the mass outside the top-M (Gaussian tail estimate) follow the prior."""
    v = beta * m['val'].astype(np.float64)
    ref = v[:, :1]
    top = np.exp(v - ref)
    rest_n = np.maximum(m['cnt'] - TOPM, 0)
    # tail: remaining profiles ~ Normal(mu, sd) truncated below the TOPM-th score; use the plain lognormal mean, capped
    tail = rest_n * np.exp(np.minimum(beta * m['mu'] + 0.5 * (beta * m['sd']) ** 2, v[:, -1]) - ref[:, 0])
    unk = pi0 * m['cnt'] * np.exp(-ref[:, 0])
    Z = top.sum(1) + tail + unk
    P = np.zeros((len(v), 10))
    lev = plevel[m['idx']]
    for l in range(10):
        P[:, l] = (top * (lev == l)).sum(1)
    P += (tail + unk)[:, None] * prior[None, :]
    return P / Z[:, None], top[:, 0] / Z


def cond_of(rows):
    """Pairing condition of a game: 0 = HD0, 1 = HD1 and target black, 2 = HD1 and target white, 3 = HD>=2."""
    h = hd[rows]; b = is_b[rows]
    return np.where(h == 0, 0, np.where(h == 1, np.where(b, 1, 2), 3))


def fit_kernel(R, t, cond, iters=200):
    """EM for K[c][t, l] maximising sum log sum_l K[c][t,l] R[s,l]  (R = P(l|side)/prior)."""
    Ks = []
    for c in range(4):
        m = cond == c
        Kc = np.full((10, 10), 0.02) + np.eye(10) * 0.4
        for d in (1, -1):
            Kc += np.eye(10, k=d) * 0.2
        Kc /= Kc.sum(1, keepdims=True)
        if m.sum() > 200:
            Rc, tc = R[m], t[m]
            for _ in range(iters):
                W = Kc[tc] * Rc
                W /= W.sum(1, keepdims=True)
                Kn = np.zeros((10, 10))
                np.add.at(Kn, tc, W)
                Kc = (Kn + 0.5) / (Kn + 0.5).sum(1, keepdims=True)
        Ks.append(Kc)
    return np.array(Ks)


def game_ll(R, Ks, cond):
    """[N,10] log-evidence of each game about the TARGET level t."""
    out = np.zeros((len(R), 10))
    for c in range(4):
        m = cond == c
        out[m] = np.log(R[m] @ Ks[c].T)
    return out


# ------------------------------------------------------------------ fit on gallery players only
rng = np.random.default_rng(21)
fit_rows = np.sort(rng.choice(np.where(gal)[0], 60000, replace=False))
mf = match(fit_rows, 'fit')
tf, cf = y[fit_rows], cond_of(fit_rows)
half = rng.random(len(fit_rows)) < 0.5
# the two halves share players; split by player instead so the CV is honest
ph = pd.Series(pid[fit_rows]).map(pd.Series(rng.random(len(players)) < 0.5)).to_numpy()
print('\nfit set: 60k gallery games; per-game log-evidence gain over the prior (nats), kernel fitted on the other half of players')
best = None
for beta in (0.05, 0.08, 0.12, 0.18, 0.25, 0.4):
    for pi0 in (0.0, 1.0, 10.0, 100.0):
        P, ptop = level_post(mf, beta, pi0)
        R = P / prior[None, :]
        gains = []
        for a in (True, False):
            Ks = fit_kernel(R[ph == a], tf[ph == a], cf[ph == a], iters=60)
            ll = game_ll(R[ph != a], Ks, cf[ph != a])
            post = ll + np.log(prior)[None, :]
            post -= np.logaddexp.reduce(post, 1, keepdims=True)
            gains.append((post[np.arange(len(post)), tf[ph != a]] - np.log(prior[tf[ph != a]])).mean())
        gain = float(np.mean(gains))
        print(f'  beta {beta:5.2f} pi0 {pi0:6.1f}  gain/game {gain:+.4f}  mean top-match posterior {ptop.mean():.3f}', flush=True)
        if best is None or gain > best[0]:
            best = (gain, beta, pi0)
_, BETA, PI0 = best
print('chosen beta', BETA, 'pi0', PI0)
P, ptop = level_post(mf, BETA, PI0)
Ks = fit_kernel(P / prior[None, :], tf, cf)
np.set_printoptions(precision=2, suppress=True, linewidth=200)
print('kernel HD0  K[t, l] (rows: target level, cols: opponent level):\n', Ks[0])
print('kernel HD1 target black:\n', Ks[1]); print('kernel HD1 target white:\n', Ks[2])
print('games per condition (fit):', np.bincount(cf, minlength=4))
np.savez(os.path.join(OUT, 'a_params.npz'), beta=BETA, pi0=PI0, K=Ks, prior=prior, K_open=K_OPEN, mu=MU)

# ------------------------------------------------------------------ calib: score alone
cp = pd.read_csv(stacker.CALIB_POOL, dtype={'player_id': str})
crow = cp['gid'].to_numpy(np.int64)
assert (part[crow] == 'calib').all()
mc = match(crow, 'calib')
Pc, ptc = level_post(mc, BETA, PI0)
gl = game_ll(Pc / prior[None, :], Ks, cond_of(crow))
print(f'\ncalib pool: {len(crow)} games; mean top-match posterior {ptc.mean():.3f} (fit set {ptop.mean():.3f}); share with top posterior > 0.5: {(ptc > 0.5).mean():.3f} (fit {(ptop > 0.5).mean():.3f})')
draws = stacker.calib_draws(R=200, seed=0)
ql = ek.aggregate_questions(crow, gl.astype(np.float32), draws, agg='sumlogp')    # sum of game log-evidence, renormalised
res = ek.evaluate_questions(ql, 'calib', draws)
print(ek.format_result(res, 'direction A alone, calib draws (uniform prior)'))
np.savez(os.path.join(OUT, 'a_calib_game_ll.npz'), gid=crow, logp=gl.astype(np.float32))
print('done', round(time.time() - t0), 's')
