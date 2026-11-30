"""rank-024 l1: a personal pairing profile for every gallery player (validation gallery, CALIB only).

Direction A turns a recognised opponent G into evidence through his LEVEL: rho[c, t, level_G]. But G's own file shows
whom G actually plays: the opponents in it that are recognised as labelled players give a personal distribution of
opponent levels, N_G[c', m] (soft counts). A strong 1D who mostly meets 2D players says more than "1D".

    e[t] = p_none + sum_G p_G * rho[c, t, level_G] * r_G[t]
    r_G[t] = (N_G[c', t] + kappa * pi0[c', level_G, t]) / ((n_G[c'] + kappa) * pi0[c', level_G, t])

pi0[c', l, t] = the level table's own prediction of "level of an opponent of a level-l player" (rho times the opponent
level frequencies); c' = the game condition seen from G's side. kappa -> infinity gives today's formula exactly.
The soft counts come from the gallery games only (rank labels of gallery players only). kappa is chosen by the calib
cross-entropy of stack + A on one half of the calib players and reported on the other.

    IDPIPE_RUNS="val:sid_val_d20,sid_val_w192" IDPIPE_TAG=_e2dx IDPIPE_FIT=e2dx python l1_personal.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import idpipe as ip  # noqa: E402

R = 8
KAPPAS = (1e9, 300.0, 100.0, 30.0, 10.0, 3.0)
FLIP = np.array([0, 2, 1, 3])
THR = float(dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a).get('thr', 0))


def personal_counts(X, PB):
    """N[player, c, m]: soft counts of the levels of the recognised opponents in every gallery player's own file."""
    labB = X.load('ens_lab_poolB.npz')
    idx, val = labB['idx'][:, :ip.TOPM], labB['val'][:, :ip.TOPM]
    X.guard_lab(dict(rows=labB['rows'], idx=idx, val=val), 'ens_lab_poolB (as read by l1)', True)
    p, _ = ip.lab_probs(idx, val, PB['a'], PB['c0'])
    rows = labB['rows']
    if THR > 0:                 # control: only sides recognised with confidence count, and only their first candidate
        keep = p[:, 0] >= THR
        p = np.where(keep[:, None] & (np.arange(p.shape[1])[None, :] == 0), p, 0.0)
        print('personal counts from confident sides only (top p >= %.2f): %d of %d sides' % (THR, keep.sum(), len(keep)))
    N = np.zeros((len(X.players), 4, 10))
    np.add.at(N, (np.repeat(X.pid[rows], p.shape[1]), np.repeat(X.cond[rows], p.shape[1]), X.plevel[idx].ravel()), p.ravel())
    return N


def main():
    X = ip.Ctx('val')
    X.classes()
    P, PB = ip._load_params()
    rho = P['rho']
    N = personal_counts(X, PB)
    n = N.sum(2)
    Pm = N.sum(0) + 0.5
    Pm /= Pm.sum(1, keepdims=True)                                     # P(opponent level m | c)
    pi0 = rho * Pm[:, None, :]                                         # [c, own level l, opponent level m]
    print('pi0 rows should sum to 1: min %.3f max %.3f (conditions 0-2)' % (pi0[:3].sum(2).min(), pi0[:3].sum(2).max()))
    pi0 = pi0 / pi0.sum(2, keepdims=True)
    # The table's prediction is not what these soft counts average to (other encoders, other sharpness), so the reference
    # is the level's OWN average profile under the same counts: personal deviations then average to zero inside a level.
    emp = np.zeros((4, 10, 10))
    np.add.at(emp, (np.repeat(np.arange(4), len(X.players)), np.tile(X.plevel, 4)), N.transpose(1, 0, 2).reshape(-1, 10))
    print('level table vs the level averages of the soft counts (even games): mean opponent level differs by',
          np.round(((emp[0] / emp[0].sum(1, keepdims=True) - pi0[0]) * np.arange(10)).sum(1), 2))
    pi0 = (emp + 5.0 * pi0) / (emp.sum(2, keepdims=True) + 5.0)
    gal = X.gal_player & (n.sum(1) > 0)
    print('gallery players with recognised opponents: %d; soft count per player (all conditions): median %.1f, quartiles %.1f / %.1f' % (
        gal.sum(), np.median(n.sum(1)[gal]), *np.percentile(n.sum(1)[gal], [25, 75])))
    # how much do personal profiles differ from the level's profile? (even games, players with >= 20 soft counts)
    m = gal & (n[:, 0] >= 20)
    obs = N[m, 0] / n[m, 0][:, None]
    exp = pi0[0][X.plevel[m]]
    lev = np.arange(10)
    print('even games, %d players with >= 20 recognised opponents: mean opponent level, personal minus level table: sd %.2f levels '
          '(binomial noise alone would give about %.2f)' % (m.sum(), ((obs - exp) * lev).sum(1).std(),
                                                             np.sqrt(((exp * lev ** 2).sum(1) - (exp * lev).sum(1) ** 2) / n[m, 0]).mean()))
    lab = X.load('idc_lab_calib.npz')
    idx, val = lab['idx'][:, :ip.TOPM], lab['val'][:, :ip.TOPM]
    X.guard_lab(dict(rows=lab['rows'], idx=idx, val=val), 'idc_lab_calib (as read by l1)', False)
    rows = lab['rows']
    p, pn = ip.lab_probs(idx, val, P['a'], P['c0'])
    c = X.cond[rows]
    cf = FLIP[c]
    lev_g = X.plevel[idx]                                              # [n, M]
    base = np.stack([rho.ravel()[c[:, None] * 100 + lev_g + 10 * t] for t in range(10)], 2)        # rho[c, t, lev_g]: [n, M, 10]
    Ng = N[idx, cf[:, None]]                                           # [n, M, 10]
    ng = n[idx, cf[:, None]]                                           # [n, M]
    p0 = pi0[cf[:, None], lev_g]                                       # [n, M, 10]
    d = X.draws('calib', R)
    stc = np.load(os.path.join(ip.OUT, 'stack_dev2calib.npz'))['logp'][:R]
    stc = stc - np.logaddexp.reduce(stc, -1, keepdims=True)
    gidx = np.full(X.N, -1)
    gidx[rows] = np.arange(len(rows))
    pos = gidx[d['gids']]
    assert (pos >= 0).all()
    labq = d['label']
    u, inv = np.unique(d['pid'], return_inverse=True)
    ph = (np.random.default_rng(1).random(len(u)) < 0.5)[inv.reshape(d['pid'].shape)]

    def to_q(gl):
        lp = gl[pos]
        out = np.empty((R, d['n'].shape[1], 10))
        for k in range(R):
            g0, g1 = d['goff'][k], d['goff'][k + 1]
            out[k] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][k])[:-1]]), axis=0)
        return out

    def ce(lp, m=None):
        lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
        v = -np.take_along_axis(lp, labq[..., None], -1)[..., 0]
        return float(v.mean() if m is None else v[m].mean())

    def score(lp):
        return float(np.mean([ek.per_question_score(ek.decode_expscore(lp[k]), labq[k]).mean() for k in range(R)]))

    res = {}
    for kap in KAPPAS:
        r = (Ng + kap * p0) / ((ng[..., None] + kap) * p0)
        LLa = to_q(np.log(pn[:, None] + (p[..., None] * base * r).sum(1)))
        res[kap] = (ce(stc + LLa, ph), ce(stc + LLa, ~ph))
        print('  kappa %-6g: stack x A CE %.4f score %.4f | halves %.4f / %.4f' % (kap, ce(stc + LLa), score(stc + LLa), *res[kap]), flush=True)
    # ---- offset model: ONE number per gallery player, the shift of the mean level of his recognised opponents against
    # the level table, shrunk by empirical Bayes (prior variance tau2 by the method of moments; nothing tuned on calib),
    # applied as an exponential tilt of the level table's prediction. gamma = 1 is the model; the others are a check.
    lv = np.arange(10)
    mu0 = (pi0 * lv).sum(2)                                            # [c, l]
    var0 = (pi0 * lv ** 2).sum(2) - mu0 ** 2
    pl = X.plevel
    dsum = ((N * lv).sum(2) - n * mu0[:, pl].T).sum(1)                 # sum over conditions of n_c * (mean_c - mu0_c)
    nall = n.sum(1)
    v0 = (n * var0[:, pl].T).sum(1) / np.maximum(nall, 1e-9)           # count-weighted table variance
    big = gal & (nall >= 20)
    raw = dsum[big] / nall[big]
    tau2 = max(1e-6, raw.var() - (v0[big] / nall[big]).mean())
    delta = dsum / (nall + v0 / tau2 + 1e-9)
    print('offset model: %d players with >= 20 soft counts: sd of the raw offset %.3f, noise %.3f -> tau %.3f levels; '
          'shrunk offsets of all gallery players: sd %.3f' % (big.sum(), raw.std(), np.sqrt((v0[big] / nall[big]).mean()), np.sqrt(tau2), delta[gal].std()))
    m0g, v0g = mu0[cf[:, None], lev_g], var0[cf[:, None], lev_g]      # [n, M]
    for gam in (0.0, 0.5, 1.0, 1.5):
        tilt = np.exp(gam * (delta[idx] / v0g)[..., None] * (lv[None, None, :] - m0g[..., None]))
        r = tilt / (p0 * tilt).sum(2, keepdims=True)
        LLa = to_q(np.log(pn[:, None] + (p[..., None] * base * r).sum(1)))
        print('  offset, gamma %.1f: stack x A CE %.4f score %.4f | halves %.4f / %.4f' % (gam, ce(stc + LLa), score(stc + LLa), ce(stc + LLa, ph), ce(stc + LLa, ~ph)), flush=True)
    ka = min(KAPPAS, key=lambda k: res[k][0])
    kb = min(KAPPAS, key=lambda k: res[k][1])
    print('kappa chosen on half 1: %g -> half 2 CE %.4f (today %.4f) | chosen on half 2: %g -> half 1 CE %.4f (today %.4f)' % (
        ka, res[ka][1], res[1e9][1], kb, res[kb][0], res[1e9][0]))


if __name__ == '__main__':
    main()
