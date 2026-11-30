"""Step 5: turn style-match scores (s4) into evidence about the question player's level.

  A. opponent of a question game recognised as labelled player i with probability p_i:
       e[t] = p_none + sum_i p_i * rho_c[t, level_i]
  B. the question player recognised (probability w) as the opponent in a labelled player's game, target level l:
       e[t] = 1 - w + w * rho_c[l, t]
  rho_c[a, b] = P(target level a, opponent level b | c) / (P(a | c) P(b | c)): the pairing lift, per condition
  c in {HD0, HD1 target black, HD1 target white, HD>=2}, c always taken from the labelled target's side.
  Question evidence = sum of log e over its matches; A and B add (LL = LL_A + LL_B).

Match probabilities are a softmax over [labelled candidates (a * score), question candidates (aq * score + bq),
nobody (c0)].

    s5_evidence.py fit     fit (a, c0, rho) on gallery games, (aq, bq) on gsim; report gsim and CALIB. Writes params.
    s5_evidence.py dev     frozen params -> dev draws 0..19, alone and multiplied into the stage-F stack (one dev read)
"""
import sys, os, json, time
import numpy as np, pandas as pd
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

OUT = os.path.join(oppid.DATA, 'oppid')
CMD = sys.argv[1] if len(sys.argv) > 1 else 'fit'
PREFIX = sys.argv[2] if len(sys.argv) > 2 else 'sim'          # score files prefix: 'sim' (s4, NB) or 'nnw_sim' ... (s6)
OPTS = dict(kv.split('=', 1) for kv in sys.argv[3:])
# fitb=gsim|calib : where the two question-profile parameters are fitted. gsim players are classes of the style
#                   encoder, so encoder-based scores must use calib (calib is then in-sample for those 2 numbers).
# afit=<npy>      : restrict the fit of (a, c0) to these gids (the encoder's held-out games: unseen games, as at test).
FITB = OPTS.get('fitb', 'gsim')
AFIT = OPTS.get('afit')
DEDUPE = OPTS.get('dedupe', '1') == '1'
NAME = OPTS.get('name', PREFIX)                              # name of the fitted parameter set (default: the prefix)
PARAMS = os.path.join(HERE, f's5_params_{NAME}.json')
t0 = time.time()
np.set_printoptions(precision=2, suppress=True, linewidth=220)


def say(*a):
    print(f'[{time.time() - t0:5.0f}s]', *a, flush=True)


g, _ = oppid.load_train()
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
y = g['y'].to_numpy(); hd = g['hd'].to_numpy()
plevel = np.zeros(len(players), int); plevel[pid] = y
cond = np.where(hd == 0, 0, np.where(hd == 1, np.where(is_b, 1, 2), 3))
sim_players = set(pd.read_csv(os.path.join(OUT, 'gsim_players.csv'))['player_id'])
p_is_sim = np.isin(players, list(sim_players))
NEG = -1e30
STATS = {}
_BASE = {}


TOPM = 12                                                   # labelled candidates used per query side
RMAX = int(OPTS.get('rmax', 0))


def load(name):
    z = np.load(os.path.join(OUT, name))
    d = {k: z[k] for k in z.files}
    if '_lab_' in name:                                     # s6 keeps 50 candidates for the small sets (for s10)
        d['idx'], d['val'] = d['idx'][:, :TOPM], d['val'][:, :TOPM]
    if '_q_' in name and RMAX and d['n'].shape[0] > RMAX:   # rmax=<R>: use only draws 0..R-1 (to compare runs on the same draws)
        d['qi'], d['qv'] = d['qi'][:, :RMAX], d['qv'][:, :RMAX]
        for k in ('pid', 'label', 'n', 'black'):
            d[k] = d[k][:RMAX]
    return d


def lab_probs(idx, val, a, c0, drop_sim=False):
    """softmax over [a * val_i, c0] -> (p [N,M], p_none [N], logZ [N])."""
    lg = a * val.astype(np.float64)
    lg[~np.isfinite(lg)] = NEG
    if drop_sim:
        lg = np.where(p_is_sim[idx], NEG, lg)
    mx = np.maximum(lg.max(1), c0)
    e = np.exp(lg - mx[:, None]); en = np.exp(c0 - mx)
    Z = e.sum(1) + en
    return e / Z[:, None], en / Z, mx + np.log(Z)


def fit_rho(p, lev, t, c, iters=40):
    """Pairing lift rho[c][a, b] from soft identifications (EM on the joint counts of (target level, opponent level))."""
    rho = np.ones((4, 10, 10))
    flat = ((c[:, None] * 10 + t[:, None]) * 10 + lev).ravel()
    psum = p.sum(1)
    for _ in range(iters):
        lift = rho.ravel()[flat].reshape(lev.shape)                # [N, M]
        num = p * lift
        resp = num / (1 - psum + num.sum(1))[:, None]
        J = np.bincount(flat, weights=resp.ravel(), minlength=400).reshape(4, 10, 10)
        J += 0.5
        new = J * J.sum((1, 2), keepdims=True) / (J.sum(2, keepdims=True) * J.sum(1, keepdims=True))
        if np.abs(new - rho).max() < 1e-4:
            rho = new; break
        rho = new
    return rho


def game_evidence_A(p, pn, lev, c, rho):
    """[N,10]: log e[t] of each query side for target level t."""
    out = np.empty((len(p), 10))
    rf = rho.ravel()
    base = c[:, None] * 100 + lev                                   # index of rho[c, t, lev] is base + 10 * t
    for t in range(10):
        out[:, t] = np.log(pn + (p * rf[base + 10 * t]).sum(1))
    return out


def evidence_B(q, lab, P, drop_sim, R_use=None):
    """LL_B [R,Q,10] for the question set q (s4 q_*.npz) against pool-B sides with labelled competition `lab`."""
    rows = q['rows']
    assert (rows == lab['rows']).all()
    R, Q = q['n'].shape
    R = R if R_use is None else min(R, R_use)
    ck = (id(lab), P['a'], P['c0'], drop_sim)
    if _BASE.get('key') != ck:                                       # (a, c0) are fixed while (aq, bq) are searched
        lgl = P['a'] * lab['val'].astype(np.float64)
        lgl[~np.isfinite(lgl)] = NEG
        if drop_sim:
            lgl = np.where(p_is_sim[lab['idx']], NEG, lgl)
        mx_ = np.maximum(lgl.max(1), P['c0'])
        _BASE.update(key=ck, mx=mx_, base=np.exp(lgl - mx_[:, None]).sum(1) + np.exp(P['c0'] - mx_))
    mx, base = _BASE['mx'], _BASE['base']                            # labelled + nobody, relative to exp(mx)
    keep = ~p_is_sim[pid[rows]] if drop_sim else np.ones(len(rows), bool)
    lG, cG = y[rows], cond[rows]
    rho = P['rho']
    LL = np.zeros((R, Q, 10))
    WS = np.zeros((R, Q)); N50 = np.zeros((R, Q))               # expected / confident number of matched sides
    # Only sides whose best question score is in the top 30% of this question set can be matches under any
    # sensible threshold; the rest are skipped (their weight is treated as 0). Cached per question set.
    if '_cand' not in q:                                             # cached inside the question-set dict itself
        v0 = q['qv'][:, :, 0]
        t_low = float(np.quantile(v0[::11][v0[::11] > -1e8], 0.70))
        q['_cand'] = [np.flatnonzero(v0[:, r] > t_low) for r in range(q['n'].shape[0])]
    for r in range(R):
        c = q['_cand'][r]
        c = c[keep[c]]
        qi, qv = q['qi'][c, r], q['qv'][c, r].astype(np.float64)
        with np.errstate(under='ignore'):
            e = np.exp(np.clip(P['aq'] * qv + P['bq'] - mx[c, None], -700.0, 50.0)) * (qi >= 0)
        Z = base[c] + e.sum(1)
        qq, ww, ss = [], [], []
        for k in range(2):
            w = e[:, k] / Z
            m = (qi[:, k] >= 0) & (w > 1e-4)
            qq.append(qi[m, k].astype(np.int64)); ww.append(w[m]); ss.append(c[m])
        qq, ww, ss = np.concatenate(qq), np.concatenate(ww), np.concatenate(ss)
        if not len(qq):
            continue
        WS[r] = np.bincount(qq, weights=ww, minlength=Q); N50[r] = np.bincount(qq, weights=(ww > 0.5).astype(float), minlength=Q)
        if DEDUPE:
            # Several games against the same labelled player carry ONE label, not several independent ones:
            # merge them into "at least one of these is a true match" (per question, labelled player, condition).
            key = (qq * len(players) + pid[rows[ss]]) * 4 + cG[ss]
            uk, inv = np.unique(key, return_inverse=True)
            wg = 1.0 - np.exp(np.bincount(inv, weights=np.log1p(-np.minimum(ww, 1 - 1e-9))))
            first = np.zeros(len(uk), np.int64); first[inv] = np.arange(len(inv))
            qg, sg = qq[first], ss[first]
            contrib = np.log1p(wg[:, None] * (rho[cG[sg], lG[sg], :] - 1.0))
        else:
            qg = qq
            contrib = np.log1p(ww[:, None] * (rho[cG[ss], lG[ss], :] - 1.0))               # [n, 10] over t (opponent level)
        for t in range(10):
            LL[r, :, t] = np.bincount(qg, weights=contrib[:, t], minlength=Q)
    STATS['wsum'], STATS['n50'] = WS, N50
    return LL


def qeval(LL, q, title, split='calib'):
    R = LL.shape[0]
    d = dict(label=q['label'][:R], pid=q['pid'][:R], n=q['n'][:R])
    ql = LL - np.logaddexp.reduce(LL, 2, keepdims=True)
    res = ek.evaluate_questions(ql, 'holdout', d, final=True, boot=200) if split == 'holdout_final' else ek.evaluate_questions(ql, split, d, boot=200)
    ce = -np.take_along_axis(ql, d['label'][:, :, None], 2).mean()
    print(ek.format_result(res, title) + f'\n  question CE {ce:.4f} (uniform 2.3026)', flush=True)
    return res


def question_A(game_ll, gids, draws):
    return ek.aggregate_questions(np.asarray(gids, np.int64), game_ll.astype(np.float32), draws, agg='sumlogp')


def sum_games(game_ll, gid_index, d):
    """Unnormalised sum of per-game evidence per question: [R,Q,10]."""
    R, Q = d['n'].shape
    pos = gid_index[d['gids']]
    assert (pos >= 0).all()
    lp = game_ll[pos]
    out = np.empty((R, Q, 10))
    for r in range(R):
        g0, g1 = d['goff'][r], d['goff'][r + 1]
        starts = np.concatenate([[0], np.cumsum(d['n'][r])[:-1]])
        out[r] = np.add.reduceat(lp[g0:g1], starts, axis=0)
    return out


def draws_of(name, R):
    if name == 'calib':
        d = stacker.calib_draws(R=200, seed=0)
    elif name == 'dev':
        d = ek.make_draws('dev', R=200)
    else:
        raise ValueError(name)
    return dict(pid=d['pid'][:R], label=d['label'][:R], n=d['n'][:R], gids=d['gids'][:d['goff'][R]], goff=d['goff'][:R + 1])


# ref=<prefix>: PREFIX holds only re-ranked labelled candidates for the small query sets (s10: encoder + NB
# opening scores). Pool B, the question files, rho and the direction-B numbers then come from the encoder-only
# run <ref>, whose scores are on a different scale.
# ref names a fitted parameter set (s5_params_<ref>.json). qfiles=<prefix> selects the question files of
# direction B (default: those of the pool-B prefix; nbq_sim = NB opening profiles from s11).
REF = OPTS.get('ref')
PJ = json.load(open(PARAMS)) if CMD in ('dev', 'test', 'holdout') else None
if PJ:
    REF = PJ.get('ref')
RJ = json.load(open(os.path.join(HERE, f's5_params_{REF}.json'))) if REF else None
BPREFIX = RJ['prefix'] if RJ else PREFIX
QPREFIX = (PJ or {}).get('qfiles') or (RJ or {}).get('qfiles') or OPTS.get('qfiles') or BPREFIX
labB = load(f'{BPREFIX}_lab_poolB.npz')
rowsB = labB['rows']


def load_params():
    Pj = json.load(open(PARAMS))
    P = dict(a=Pj['a'], c0=Pj['c0'], aq=Pj['aq'], bq=Pj['bq'], rho=np.array(Pj['rho']), use_b=Pj.get('use_b', True))
    PB = dict(P, a=Pj.get('a_ref', Pj['a']), c0=Pj.get('c0_ref', Pj['c0']))       # pool-B competition scale
    return P, PB


def ce_of(ql, lab):
    ql = ql - np.logaddexp.reduce(ql, 2, keepdims=True)
    return float(-np.take_along_axis(ql, lab[:, :, None], 2).mean())


if CMD == 'joint':
    # The match softmax is set so that the evidence ADDS to the stack: criterion = cross-entropy of
    # (stack + LL) on calib. Reason (s8_joint_calib.py): chosen by the level likelihood of a game alone, the
    # softmax spreads over "style neighbours" whose levels track apparent strength, which the stack already
    # has; only real recognitions are new information. 4 numbers are fitted on calib (400 players):
    #   A: slope a, "nobody" offset c0 (grid 6 x 5);  B: slope aq, threshold thr (grid 4 x 4 + Nelder-Mead).
    # rho is always estimated on gallery games. Dev stays untouched until `dev`.
    R_FIT = 8
    qc = load(f'{QPREFIX}_q_calib.npz'); labc = load(f'{PREFIX}_lab_calib.npz')
    dc = draws_of('calib', qc['n'].shape[0])
    assert (dc['pid'] == qc['pid']).all()
    R_FIT = min(R_FIT, qc['n'].shape[0])
    say('direction-B question files:', QPREFIX, '| draws', qc['n'].shape[0], '| pool-B prefix', BPREFIX)
    stc = np.load(os.path.join(OUT, 'stack_dev2calib.npz'))['logp'][:dc['n'].shape[0]]
    cidx = np.full(len(g), -1); cidx[labc['rows']] = np.arange(len(labc['rows']))
    rng = np.random.default_rng(5)
    sel = rng.choice(len(rowsB), 100000, replace=False)
    fi, fv, tF, cF = labB['idx'][sel], labB['val'][sel], y[rowsB[sel]], cond[rowsB[sel]]
    med, sd = float(np.median(labc['val'][:, 0])), float(labc['val'][:, 0].std())
    say('stack alone on calib: CE', round(ce_of(stc, dc['label']), 4), '| top labelled score on calib: median', round(med, 2), 'sd', round(sd, 2))
    best = None
    if OPTS.get('agrid') == 'idc':
        # s15 files hold calibrated logits relative to "nobody": a = 1, c0 = 0 is the identity-calibrated posterior.
        # The grid lets calib sharpen it (a) and move the "nobody" level (c0); printed as a_sd = a, k = c0.
        agrid = [(a_, c_, a_, c_) for a_ in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0) for c_ in (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.5)]
    else:
        agrid = [(a_sd, k, a_sd / sd, a_sd / sd * (med + k * sd)) for a_sd in (1.0, 1.5, 2.0, 3.0, 4.5, 7.0) for k in (0.0, 1.0, 2.0, 3.0, 4.0)]
    for a_sd, k, a, c0 in agrid:
        if True:
            if REF:
                rho = np.array(RJ['rho'])
            else:
                p, pn, _ = lab_probs(fi, fv, a, c0)
                rho = fit_rho(p, plevel[fi], tF, cF, iters=12)
            p, pn, _ = lab_probs(labc['idx'], labc['val'], a, c0)
            LLa = sum_games(game_evidence_A(p, pn, plevel[labc['idx']], cond[labc['rows']], rho), cidx, dc)
            v = ce_of(stc + LLa, dc['label'])
            print(f'  A: a*sd {a_sd:3.1f} nobody at median + {k:.0f} sd: mean p_none {pn.mean():.3f} share top p > 0.5 {(p[:, 0] > 0.5).mean():.3f} | A alone CE {ce_of(LLa, dc["label"]):.4f} | stack x A CE {v:.4f}', flush=True)
            if best is None or v < best[0]:
                best = (v, a, c0)
    _, A_, C0 = best
    if REF:
        rho = np.array(RJ['rho'])
    else:
        sel = rng.choice(len(rowsB), 300000, replace=False)
        p, pn, _ = lab_probs(labB['idx'][sel], labB['val'][sel], A_, C0)
        rho = fit_rho(p, plevel[labB['idx'][sel]], y[rowsB[sel]], cond[rowsB[sel]])
    say('A chosen a', A_, 'c0', C0, '| stack x A CE', round(best[0], 4))
    print('rho HD0 (rows target level, cols opponent level):\n', rho[0])
    print('rho HD1, target black:\n', rho[1]); print('rho HD1, target white:\n', rho[2])
    P = dict(a=A_, c0=C0, rho=rho, aq=A_, bq=0.0)
    p, pn, _ = lab_probs(labc['idx'], labc['val'], A_, C0)
    LLa = sum_games(game_evidence_A(p, pn, plevel[labc['idx']], cond[labc['rows']], rho), cidx, dc)

    if REF:                                                   # direction B exactly as in the reference run
        P.update(aq=RJ['aq'], bq=RJ['bq'])
        PB = dict(P, a=RJ['a'], c0=RJ['c0'])
        use_b = bool(RJ.get('use_b', True))
        json.dump(dict(a=P['a'], c0=P['c0'], aq=P['aq'], bq=P['bq'], rho=P['rho'].tolist(), prefix=PREFIX, ref=REF, qfiles=QPREFIX,
                       a_ref=RJ['a'], c0_ref=RJ['c0'], use_b=use_b, fit='joint on calib (A only; B and rho from ref)'), open(PARAMS, 'w'))
    else:
        q1 = qc['qv'][::7, :4, 0].ravel(); q1 = q1[q1 > -1e8]
        qmed, qsd = float(np.median(q1)), float(q1.std())
        say('question-profile top score: median', round(qmed, 3), 'sd', round(qsd, 3))

        def nll(th):
            aq = max(float(th[0]), 0.05) / qsd
            P2 = dict(P, aq=aq, bq=P['c0'] - aq * (qmed + float(th[1]) * qsd))
            LL = evidence_B(qc, labB, P2, drop_sim=False, R_use=R_FIT)
            v = ce_of(stc[:R_FIT] + LLa[:R_FIT] + LL, dc['label'][:R_FIT])
            print(f'    B: aq*sd {th[0]:.3f} thr {th[1]:+.2f} sd -> stack x (A + B) CE {v:.4f}   (B alone CE {ce_of(LL, dc["label"][:R_FIT]):.4f})', flush=True)
            return v
        base_ce = ce_of(stc[:R_FIT] + LLa[:R_FIT], dc['label'][:R_FIT])
        say('stack x A CE on the', R_FIT, 'fit draws:', round(base_ce, 4))
        # NB question scores have a long tail: true matches sit ~10 sd above the median, so the grid reaches there
        grid = [(u, k) for u in (0.5, 1.0, 2.0, 4.0) for k in (2.0, 3.0, 4.0, 5.5, 7.5, 10.0, 13.0)]
        vals = [nll(th) for th in grid]
        th0 = grid[int(np.argmin(vals))]
        opt = minimize(nll, th0, method='Nelder-Mead', options=dict(maxiter=24, xatol=0.03, fatol=3e-4))
        # B is kept only for a real gain: at least 0.002 nats on the fit draws (the rule was "lowers the CE"; the
        # margin keeps a fit that merely found the noise floor from switching B on). Written before the final run.
        use_b = bool(opt.fun < base_ce - 0.002)
        P['aq'] = max(float(opt.x[0]), 0.05) / qsd
        P['bq'] = P['c0'] - P['aq'] * (qmed + float(opt.x[1]) * qsd)
        PB = P
        say('B chosen aq', P['aq'], 'bq', P['bq'], '| stack x (A + B) CE', round(float(opt.fun), 4), '| B kept:', use_b)
        json.dump(dict(a=P['a'], c0=P['c0'], aq=P['aq'], bq=P['bq'], rho=P['rho'].tolist(), prefix=PREFIX, qfiles=QPREFIX, use_b=use_b, ce_fit=float(opt.fun), ce_fit_a=base_ce, fit='joint on calib'), open(PARAMS, 'w'))
    LLb = evidence_B(qc, labB, PB, drop_sim=False)
    np.savez(os.path.join(OUT, f'{NAME}_LL_calib.npz'), LLa=LLa, LLb=LLb)
    print('B kept in the pipeline:', use_b)
    sel_ce = ce_of(stc[:R_FIT] + LLa[:R_FIT] + (LLb[:R_FIT] if use_b else 0), dc['label'][:R_FIT])
    print(f'SELECTION NUMBER ({NAME}): calib CE of the designated pipeline on draws 0-{R_FIT - 1} = {sel_ce:.4f}')
    print(f'CALIB report, {qc["n"].shape[0]} draws (the 4 match parameters were a, c0 on all 20 draws, aq, thr on draws 0-7; every draw holds all 400 calib players):')
    qeval(stc, qc, 'CALIB stack (fitted on dev) alone')
    qeval(LLa, qc, 'CALIB A alone')
    qeval(LLb, qc, 'CALIB B alone')
    qeval(stc + LLa, qc, 'CALIB stack x A')
    qeval(stc + LLb, qc, 'CALIB stack x B')
    r = qeval(stc + LLa + LLb, qc, 'CALIB stack x (A + B)')
    for n0 in (5, 10, 15, 20):
        m = qc['n'] == n0
        sc = lambda ql: np.where(ql.argmax(2) == qc['label'], 1.0, np.where(np.abs(ql.argmax(2) - qc['label']) == 1, 1 / np.e, 0.0))[m].mean()
        print(f'   n={n0:2d}: argmax score  stack {sc(stc):.4f}   stack x A {sc(stc + LLa):.4f}   stack x (A + B) {sc(stc + LLa + LLb):.4f}')

elif CMD == 'fit':
    # ---------------- A: (a, c0) and rho on gallery games (target level known, opponent side matched)
    rng = np.random.default_rng(5)
    top = labB['val'][:, 0]
    if AFIT:
        inval = np.isin(rowsB, np.load(AFIT))
        f = np.isfinite(top)
        print(f'top labelled score, opponent sides of encoder-TRAINING games: median {np.median(top[f & ~inval]):.3f} p90 {np.quantile(top[f & ~inval], .9):.3f}'
              f' | of encoder HELD-OUT games ({inval.sum()}): median {np.median(top[f & inval]):.3f} p90 {np.quantile(top[f & inval], .9):.3f}', flush=True)
        sel = np.where(inval)[0]
    else:
        sel = rng.choice(len(rowsB), 150000, replace=False)
    fr = rowsB[sel]; fi, fv = labB['idx'][sel], labB['val'][sel]
    tF, cF = y[fr], cond[fr]
    ph = (rng.random(len(players)) < 0.5)[pid[fr]]
    best = None
    scl = float(np.nanstd(np.where(np.isfinite(fv[:, 0]), fv[:, 0], np.nan)))   # score scale of this matcher
    if 'a' in OPTS:                                                # reuse a previous grid result (a=..., c0=...)
        best = (0.0, float(OPTS['a']), float(OPTS['c0']))
    for a in ([] if 'a' in OPTS else [x / scl for x in (0.25, 0.5, 1.0, 1.5, 2.5, 4.0)]):
        for c0 in [a * (np.nanmedian(np.where(np.isfinite(fv[:, 0]), fv[:, 0], np.nan)) + k * scl) for k in (-1.0, 0.0, 1.0, 2.0, 3.0)]:
            p, pn, _ = lab_probs(fi, fv, a, c0)
            lev = plevel[fi]
            gains = []
            for h in (True, False):
                rho = fit_rho(p[ph == h], lev[ph == h], tF[ph == h], cF[ph == h], iters=15)
                ev = game_evidence_A(p[ph != h], pn[ph != h], lev[ph != h], cF[ph != h], rho)
                post = ev - np.logaddexp.reduce(ev, 1, keepdims=True)      # posterior over the target level, uniform prior
                gains.append(post[np.arange(len(ev)), tF[ph != h]].mean() + np.log(10.0))
            gain = float(np.mean(gains))
            print(f'  A: a {a:4.2f} c0 {c0:5.1f}  log-posterior gain per game at the true level {gain:+.4f}  mean p_none {pn.mean():.3f}  mean top p {p[:, 0].mean():.3f}', flush=True)
            if best is None or gain > best[0]:
                best = (gain, a, c0)
    _, A_, C0 = best
    sel = rng.choice(len(rowsB), 300000, replace=False)                    # the pairing lift from a large sample
    p, pn, _ = lab_probs(labB['idx'][sel], labB['val'][sel], A_, C0)
    rho = fit_rho(p, plevel[labB['idx'][sel]], y[rowsB[sel]], cond[rowsB[sel]])
    say('A chosen a', A_, 'c0', C0)
    print('rho HD0 (rows target level, cols opponent level):\n', rho[0])
    print('rho HD1, target black:\n', rho[1]); print('rho HD1, target white:\n', rho[2])
    P = dict(a=A_, c0=C0, rho=rho, aq=A_, bq=0.0)

    # ---------------- B: (aq, bq) on gsim (NB matcher) or on calib (style encoder)
    qs = load(f'{PREFIX}_q_{FITB}.npz')

    # question logit - nobody logit = aq * (score - thr); search aq in units of 1/sd and thr in sd above the median
    q1 = qs['qv'][::7, :4, 0].ravel(); q1 = q1[q1 > -1e8]
    qmed, qsd = float(np.median(q1)), float(q1.std())
    say('question-profile top score: median', round(qmed, 3), 'sd', round(qsd, 3), '| fitted on', FITB)

    def nll(th, R_use=8):
        aq = float(th[0]) / qsd
        P2 = dict(P, aq=aq, bq=P['c0'] - aq * (qmed + float(th[1]) * qsd))
        LL = evidence_B(qs, labB, P2, drop_sim=(FITB == 'gsim'), R_use=R_use)
        ql = LL - np.logaddexp.reduce(LL, 2, keepdims=True)
        v = -np.take_along_axis(ql, qs['label'][:R_use][:, :, None], 2).mean()
        print(f'    B fit: aq*sd {th[0]:.3f} thr {th[1]:+.2f} sd -> {FITB} question CE {v:.4f}', flush=True)
        return v
    grid = [(u, k) for u in (0.5, 1.0, 2.0, 4.0) for k in (1.0, 2.0, 3.0, 4.5)]
    vals = [nll(th) for th in grid]
    th0 = grid[int(np.argmin(vals))]
    opt = minimize(nll, th0, method='Nelder-Mead', options=dict(maxiter=24, xatol=0.03, fatol=3e-4))
    P['aq'] = float(opt.x[0]) / qsd
    P['bq'] = P['c0'] - P['aq'] * (qmed + float(opt.x[1]) * qsd)
    say('B chosen aq', P['aq'], 'bq', P['bq'])
    json.dump(dict(a=P['a'], c0=P['c0'], aq=P['aq'], bq=P['bq'], rho=P['rho'].tolist(), prefix=PREFIX, fitb=FITB, afit=AFIT), open(PARAMS, 'w'))

    if FITB == 'gsim':     # gsim report (the 2 B parameters were fitted here; A parameters on gallery games)
        LLb = evidence_B(qs, labB, P, drop_sim=True)
        qeval(LLb, qs, 'gsim  B alone (fitted here)')

    # ---------------- calib: clean for A; clean for B only when fitb=gsim
    qc = load(f'{PREFIX}_q_calib.npz'); labc = load(f'{PREFIX}_lab_calib.npz')
    dc = draws_of('calib', qc['n'].shape[0])
    assert (dc['pid'] == qc['pid']).all()
    p, pn, _ = lab_probs(labc['idx'], labc['val'], P['a'], P['c0'])
    gl = game_evidence_A(p, pn, plevel[labc['idx']], cond[labc['rows']], P['rho'])
    cidx = np.full(len(g), -1); cidx[labc['rows']] = np.arange(len(labc['rows']))
    LLa = sum_games(gl, cidx, dc)
    LLb = evidence_B(qc, labB, P, drop_sim=False)
    np.savez(os.path.join(OUT, f'{PREFIX}_LL_calib.npz'), LLa=LLa, LLb=LLb)
    qeval(LLa, qc, 'CALIB A alone')
    qeval(LLb, qc, 'CALIB B alone')
    qeval(LLa + LLb, qc, 'CALIB A + B')
    for n0 in (5, 10, 15, 20):
        m = qc['n'] == n0
        ql = (LLa + LLb); pred = ql.argmax(2)
        sc = np.where(pred == qc['label'], 1.0, np.where(np.abs(pred - qc['label']) == 1, 1 / np.e, 0.0))
        print(f'   n={n0:2d}: argmax score A+B {sc[m].mean():.4f}  ({m.sum()} questions)')
    sp_ = os.path.join(OUT, 'stack_dev2calib.npz')
    if os.path.exists(sp_):                                    # s7: stage-F stack fitted on dev only, applied to calib
        stc = np.load(sp_)['logp'][:LLa.shape[0]]
        qeval(stc, qc, 'CALIB stack (fitted on dev) alone, same draws')
        qeval(stc + LLa, qc, 'CALIB stack x A')
        qeval(stc + LLb, qc, 'CALIB stack x B')
        qeval(stc + LLa + LLb, qc, 'CALIB stack x (A + B), gamma 1')
        qeval(stc + 0.5 * (LLa + LLb), qc, 'CALIB stack x (A + B), gamma 0.5')

elif CMD == 'dev':
    P, PB = load_params()
    qd = load(f'{QPREFIX}_q_dev.npz'); labd = load(f'{PREFIX}_lab_dev.npz')
    dd = draws_of('dev', qd['n'].shape[0])
    assert (dd['pid'] == qd['pid']).all()
    p, pn, _ = lab_probs(labd['idx'], labd['val'], P['a'], P['c0'])
    gl = game_evidence_A(p, pn, plevel[labd['idx']], cond[labd['rows']], P['rho'])
    didx = np.full(len(g), -1); didx[labd['rows']] = np.arange(len(labd['rows']))
    LLa = sum_games(gl, didx, dd)
    LLb = evidence_B(qd, labB, PB, drop_sim=False)
    np.savez(os.path.join(OUT, f'{NAME}_LL_dev.npz'), LLa=LLa, LLb=LLb)
    print('PIPELINE = stack x A' + (' x B' if P['use_b'] else '') + '  (B kept: %s)' % P['use_b'])
    qeval(LLa, qd, 'DEV A alone', 'dev')
    qeval(LLb, qd, 'DEV B alone', 'dev')
    qeval(LLa + LLb, qd, 'DEV A + B', 'dev')
    oof = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))
    print('oof keys', {k: oof[k].shape for k in oof.files})
    st = oof['oof'][:LLa.shape[0]]
    qeval(st, qd, 'DEV stage-F stack alone (same draws)', 'dev')
    qeval(st + LLa + (LLb if P['use_b'] else 0), qd, 'DEV PIPELINE (stack x identity)', 'dev')
    qeval(st + LLa, qd, 'DEV stack x A', 'dev')
    qeval(st + LLa + LLb, qd, 'DEV stack x (A + B)', 'dev')
    for n0 in (5, 10, 15, 20):
        mk = qd['n'] == n0
        sc = lambda ql: np.where(ql.argmax(2) == qd['label'], 1.0, np.where(np.abs(ql.argmax(2) - qd['label']) == 1, 1 / np.e, 0.0))[mk].mean()
        print(f'   n={n0:2d}: argmax score  stack {sc(st):.4f}   pipeline {sc(st + LLa + (LLb if P["use_b"] else 0)):.4f}')

elif CMD == 'test':
    # Label-free: the same frozen parameters and the same sim gallery applied to the 800 test questions
    # (s4/s6 mode simtest), next to calib and dev, to see whether the structure exists on test at all.
    P, PB = load_params()
    GALF = OPTS.get('gal') == 'final'                         # every labelled player in the gallery (cannot be validated locally)
    TP = PREFIX.replace('_sim', '_final' if GALF else '_simtest') if PREFIX != 'sim' else 'simtest'
    TPB = QPREFIX.replace('_sim', '_final' if GALF else '_simtest') if QPREFIX != 'sim' else 'simtest'
    if GALF:
        labB = load(f"{BPREFIX.replace('_sim', '_final')}_lab_poolB.npz"); rowsB = labB['rows']
        print('GALLERY = ALL labelled players; pool B =', len(rowsB), 'games. Parameters are those fitted with the validation gallery.')
    tg, _ = oppid.load_test()
    N = len(g)
    t_cond = np.where(tg['hd'].to_numpy() == 0, 0, np.where((tg['color'] == 'B').to_numpy(), 1, 2))

    def a_stats(name, lab):
        p, pn, _ = lab_probs(lab['idx'], lab['val'], P['a'], P['c0'])
        print(f'  A {name:6s} opponent sides {len(p):6d}: mean P(nobody) {pn.mean():.3f}  mean top p {p[:, 0].mean():.3f}  share top p > 0.5: {(p[:, 0] > 0.5).mean():.3f}'
              f'  > 0.9: {(p[:, 0] > 0.9).mean():.3f}  median top score {np.median(lab["val"][:, 0]):.2f}', flush=True)
        return p, pn

    def b_stats(name, q):
        evidence_B(q, labB, PB, drop_sim=False, R_use=1)
        ws, n50, n = STATS['wsum'][0], STATS['n50'][0], q['n'][0]
        print(f'  B {name:6s} questions {len(n):4d}: matched sides per question, expected {ws.mean():.2f} (n=5: {ws[n == 5].mean():.2f}, n=20: {ws[n == 20].mean():.2f})'
              f'  confident (w > 0.5) {n50.mean():.2f}  share of questions with none: {(n50 == 0).mean():.3f}', flush=True)

    print('TRANSFER CHECK (label-free, same gallery and parameters):')
    for name in ('calib', 'dev'):
        a_stats(name, load(f'{PREFIX}_lab_{name}.npz'))
    labt = load(f'{TP}_lab_test.npz') if not GALF else load(f'{TP}_lab_test.npz')
    p, pn = a_stats('test', labt)
    for name in (() if GALF else ('calib', 'dev')):            # with the full gallery only the test line is comparable
        b_stats(name, load(f'{QPREFIX}_q_{name}.npz'))
    qt = load(f'{TPB}_q_test.npz')
    b_stats('test', qt)
    # evidence for the test questions (question order = qt['pid'][0])
    gl = game_evidence_A(p, pn, plevel[labt['idx']], t_cond[labt['rows'] - N], P['rho'])
    qid = qt['pid'][0]
    qpos = pd.Series(np.arange(len(qid)), index=qid)
    LLa = np.zeros((len(qid), 10))
    np.add.at(LLa, qpos[tg['question_id'].to_numpy()[labt['rows'] - N]].to_numpy(), gl)
    LLb = evidence_B(qt, labB, PB, drop_sim=False)[0]
    np.savez(os.path.join(OUT, f'{TP}_LL_test.npz'), qid=qid, LLa=LLa, LLb=LLb)
    tag = OPTS.get('tag')
    if tag:
        stackf = OPTS.get('stack', 'test_qlogp_l1_ord_tau_full_20261110.npz')
        z = np.load(os.path.join(stacker.STACK, stackf))
        sub = pd.read_csv(stacker.SAMPLE_SUB)
        assert (z['qid'] == sub['question_id'].to_numpy()).all()
        o = qpos[sub['question_id']].to_numpy()
        variants = {'stack': z['logp'], 'stack_x_A': z['logp'] + LLa[o]}
        if P['use_b']:
            variants['stack_x_AB'] = z['logp'] + LLa[o] + LLb[o]
        np.savez(os.path.join(OUT, f'{TP}_qlogp_test_{tag}.npz'), qid=sub['question_id'].to_numpy().astype(str), **variants)
        split = np.where(sub['question_id'].str.startswith('pub'), 'public', 'private')
        preds = {}
        for vn, lp in variants.items():
            pred = np.empty(len(sub), int)
            for s_ in ('public', 'private'):
                idx = np.flatnonzero(split == s_)
                assert len(idx) == 400
                perm = np.random.default_rng([7, 0]).permutation(len(idx))
                pred[idx[perm]] = ek.decode_balanced(lp[idx[perm]], per_level=40)
            preds[vn] = pred
            if vn != 'stack':
                outp = os.path.join(HERE, 'candidates', f'candidate_{tag}_{vn}.csv')
                os.makedirs(os.path.dirname(outp), exist_ok=True)
                pd.DataFrame({'question_id': sub['question_id'], 'pred_rank': np.array(oppid.LEVELS)[pred]}).to_csv(outp, index=False, lineterminator='\n')
                print('wrote', outp)
        for vn in [v for v in variants if v != 'stack']:
            d = np.abs(preds[vn] - preds['stack'])
            print(f'  {vn}: answers changed vs the stack on {(d > 0).mean():.3f} of questions (by 1 level {(d == 1).mean():.3f}, by >= 2 {(d >= 2).mean():.3f}); public only {(d[split == "public"] > 0).mean():.3f}')
elif CMD == 'holdout':
    # THE single holdout run (protocol rank-011 section 3). Frozen stack (final L1 model, fitted on dev + calib)
    # and the frozen identity parameters. Scores: the stack on all 200 holdout draws (the protocol's number),
    # and stack vs stack x identity on draws 0-19.
    assert OPTS.get('final') == '1', 'holdout is scored once: pass final=1'
    P, PB = load_params()
    HP, HPB = PREFIX.replace('_sim', '_simho'), QPREFIX.replace('_sim', '_simho')
    labh = load(f'{HP}_lab_holdout.npz'); qh = load(f'{HPB}_q_holdout.npz')
    d = ek.make_draws('holdout', R=200)
    R = qh['n'].shape[0]
    dh = dict(pid=d['pid'][:R], label=d['label'][:R], n=d['n'][:R], gids=d['gids'][:d['goff'][R]], goff=d['goff'][:R + 1])
    assert (dh['pid'] == qh['pid']).all()
    m = stacker.load_model(os.path.join(stacker.STACK, 'final_l1_ord_tau_full_20261110.npz'))
    stacker.verify_files(m, 'holdout')
    qs = stacker.qset_from_draws(d, 'holdout', m['sources'], 'holdout')
    sth = stacker.apply(m, qs['X'][:, m['cols']], qs['n']).reshape(qs['R'], qs['Q'], 10)
    np.savez(os.path.join(OUT, 'stack_holdout_l1.npz'), logp=sth)
    res = ek.evaluate_questions(sth, 'holdout', d, final=True)
    print(ek.format_result(res, 'HOLDOUT frozen stack (final_l1), all 200 draws'))
    p, pn, _ = lab_probs(labh['idx'], labh['val'], P['a'], P['c0'])
    gl = game_evidence_A(p, pn, plevel[labh['idx']], cond[labh['rows']], P['rho'])
    hidx = np.full(len(g), -1); hidx[labh['rows']] = np.arange(len(labh['rows']))
    LLa = sum_games(gl, hidx, dh)
    LLb = evidence_B(qh, labB, PB, drop_sim=False)
    np.savez(os.path.join(OUT, f'{PREFIX}_LL_holdout.npz'), LLa=LLa, LLb=LLb)
    print('PIPELINE = stack x A' + (' x B' if P['use_b'] else '') + '  (B kept: %s)' % P['use_b'])
    qeval(sth[:R], qh, f'HOLDOUT frozen stack, draws 0-{R - 1}', 'holdout_final')
    qeval(sth[:R] + LLa + (LLb if P['use_b'] else 0), qh, f'HOLDOUT PIPELINE (stack x identity), draws 0-{R - 1}', 'holdout_final')
    qeval(sth[:R] + LLa, qh, 'HOLDOUT stack x A', 'holdout_final')
    qeval(sth[:R] + LLa + LLb, qh, 'HOLDOUT stack x (A + B)', 'holdout_final')
    for n0 in (5, 10, 15, 20):
        mk = qh['n'] == n0
        sc = lambda ql: np.where(ql.argmax(2) == qh['label'], 1.0, np.where(np.abs(ql.argmax(2) - qh['label']) == 1, 1 / np.e, 0.0))[mk].mean()
        print(f'   n={n0:2d}: argmax score  stack {sc(sth[:R]):.4f}   pipeline {sc(sth[:R] + LLa + (LLb if P["use_b"] else 0)):.4f}')
say('done')
