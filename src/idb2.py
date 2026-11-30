"""rank-024 idb2: direction B from encoder prototypes, scored PER QUESTION.

rank-020's direction B keeps, for every pool-B side, its two best question candidates and turns the RAW score into a
match weight with one global slope and threshold. But every question prototype has its own score level and spread
over the pool, so a global threshold on raw scores throws most true matches away (rank-024 notes, section 6).

Here every question looks at the whole pool itself:
    score(side, question) = scale * cosine(centred side embedding, centred question prototype)     [as rank-020 s6]
    z = (score - mean_q) / sd_q      mean / sd over all pool sides of the question's colour (label-free)
    the K best sides of each question are kept (pool row, z)
    weight of a kept side:  w = e / (lab + 1 + e),  e = exp(alpha * (z - c * z_K) + beta),   z_K = the question's K-th best z
        (the tail anchor: how far a side stands above the question's OWN null tail; a plain z has c = 0)
        lab = sum_i exp(a_ref * score_i - c0_ref) over the side's labelled candidates (encoder + NB, as rank-020)
    evidence: LLb[t] = sum over the question's kept sides of log(1 + w * (rho[cond, owner level, t] - 1)),
        sides of one owner merged first (rank-020 DEDUPE).
(alpha, beta, c) are the only fitted numbers: calib cross-entropy of stack + A + B in the validation-gallery config.

    python -X utf8 src/idb2.py <cfg> top [set]      -> data/oppid/<cfg>/b2_top_<set>.npz   (label-free)
    python -X utf8 src/idb2.py val fit              -> logs/trials/rank-024-loo-gallery-fpp/b2_params.json   (calib labels)
    python -X utf8 src/idb2.py <cfg> evid [set]     -> data/oppid/<cfg>/LLb2_<set>.npz     (label-free; prints no score)
Several encoders: IDB2_RUNS=run1,sid_val_s7 averages their z-scores (each run's own centre, scale and prototypes).
"""
import json
import os
import sys

import numpy as np

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import idpipe as ip  # noqa: E402  (forces CPU unless IDPIPE_DEVICE=cuda)
import oppid  # noqa: E402

OTHER = os.environ.get('IDB2_OTHER') == '1'      # match a question against pool sides of the colour it does NOT hold (weaker; own fit)
BASE_B = os.environ.get('IDB2_BASE_B', '')       # fit only: file in the config folder whose LLb is already part of the evidence
K_TOP = 64
R_USE = 8
TRIAL = os.path.join(ip.ROOT, 'logs', 'trials', 'rank-024-loo-gallery-fpp')
PFILE = os.path.join(TRIAL, os.environ.get('IDB2_PARAMS', 'b2a_params.json'))      # b2_params.json: the first version (c = 0)
say, guard = ip.say, ip.guard


def runs_of(X):
    """Encoders whose prototype z-scores are averaged: IDB2_RUNS (same list for every config; calib experiments), else
    the config's encoders of idpipe (IDPIPE_RUNS, or the single default run)."""
    r = os.environ.get('IDB2_RUNS')
    return [os.path.join(oppid.DATA, 'sid', x) for x in r.split(',')] if r else list(X.runs)


def tag_of():
    return os.environ.get('IDB2_TAG', '')


def questions(X, s):
    """dict(pid [R,Q], n [R,Q], gids [sum n], black [R,Q]) of the set's questions; test: R = 1, gids >= N."""
    if s == 'test':
        d = X.test_questions()
        side_black = np.concatenate([X.is_b, (X.tg['color'] == 'B').to_numpy()])
    else:
        d = X.draws(s, R_USE)
        side_black = X.is_b
        guard((X.part[d['gids']] == s).all(), '%s b2 %s: every question game belongs to part %s' % (X.name, s, s))
    n = d['n']
    first = d['gids'][np.concatenate([[0], np.cumsum(n.ravel())[:-1]])]
    return dict(pid=d['pid'], n=n, gids=d['gids'], black=side_black[first].reshape(n.shape), label=d.get('label'))


def stage_top(X, only=None):
    """Per colour (a question holds one colour, so only sides of that colour can be its player's):
    pass 1 = mean / sd of every question's scores over the pool, pass 2 = z-scores and the K best sides per question.
    score z = mean over the encoders of z_enc  [+ IDB2_GAMMA * z_nb, the NB opening-profile score of rank-020 s11]."""
    import torch
    X.classes()
    pool = X.poolB
    opp_black = ~X.is_b[pool]                                          # colour of the anonymous opponent's side
    gamma = float(os.environ.get('IDB2_GAMMA', 0.0))
    CH = 8192
    for s in X.c['sets']:
        if only not in (None, s):
            continue
        q = questions(X, s)
        R, Q = q['n'].shape
        prof = np.repeat(np.arange(R * Q), q['n'].ravel())
        qb = q['black'].ravel()
        g_ = q['gids']
        protos = []                                                    # per encoder: (opp memmap, centre, scale, prototypes [RQ, E])
        for run in runs_of(X):
            opp = np.load(os.path.join(run, 'emb_train_opp.npy'), mmap_mode='r')
            scale = torch.load(os.path.join(run, 'best.pth'), map_location='cpu', weights_only=False)['cfg']['scale']
            rs = np.random.default_rng(0).choice(np.where(X.part == 'gallery')[0], 50000, replace=False)      # the centre of rank-020 s6
            MU = np.asarray(opp[np.sort(rs)], np.float32).mean(0)
            if s == 'test':
                eq = np.asarray(np.load(os.path.join(run, 'emb_test_own.npy'), mmap_mode='r')[g_ - X.N], np.float32)
            else:
                own = np.load(os.path.join(run, 'emb_train_own.npy'), mmap_mode='r')
                eq = np.asarray(own[np.sort(g_)], np.float32)[np.argsort(np.argsort(g_))]
            assert (np.abs(eq).sum(1) > 0).all(), 'a question game has no own-side embedding in %s' % run
            P = np.zeros((R * Q, eq.shape[1]), np.float32)
            np.add.at(P, prof, ip.unit(eq - MU[None, :]))
            protos.append((opp, MU, scale, ip.unit(P)))
        if gamma:
            first_tr = oppid.first_plies(X.mv, X.g['start'].to_numpy(), 2 * ip.K_OPEN + 2)
            first_te = oppid.first_plies(X.tmv, X.tg['start'].to_numpy(), 2 * ip.K_OPEN + 2) if s == 'test' or X.tg is not None else None
            side_black_all = np.concatenate([X.is_b, (X.tg['color'] == 'B').to_numpy()])
        top_i = np.zeros((R * Q, K_TOP), np.int64)
        top_z = np.full((R * Q, K_TOP), -99.0, np.float32)
        for black in (True, False):
            qsel = np.where(qb == black)[0]
            psel = np.where(opp_black == (black != OTHER))[0]          # IDB2_OTHER=1: the pool sides of the OTHER colour
            if not len(qsel):
                continue
            scorers = []                                               # functions: pool positions -> [n, len(qsel)] raw scores
            for opp, MU, scale, P in protos:
                Pq = np.ascontiguousarray(P[qsel].T)
                scorers.append(lambda ii, opp=opp, MU=MU, scale=scale, Pq=Pq: scale * ip.unit(np.asarray(opp[pool[ii]], np.float32) - MU[None, :]) @ Pq)
            wts = [1.0 / len(protos)] * len(protos)
            if gamma:
                T = oppid.CondTokens([first_tr, first_te], black, K=ip.K_OPEN)
                keep = side_black_all[g_] == black
                newid = np.full(R * Q, -1)
                newid[qsel] = np.arange(len(qsel))
                M = oppid.CondMatcher(T, g_[keep], newid[prof[keep]], len(qsel), mu=ip.MU)
                scorers.append(lambda ii, M=M: M.scores(pool[ii]).astype(np.float32))
                wts.append(gamma)
            stats = []
            for f in scorers:                                          # pass 1
                s1, s2 = np.zeros(len(qsel)), np.zeros(len(qsel))
                for s0 in range(0, len(psel), CH):
                    S = f(psel[s0:s0 + CH])
                    s1 += S.sum(0, dtype=np.float64)
                    s2 += (S * S).sum(0, dtype=np.float64)
                mean = s1 / len(psel)
                stats.append((mean.astype(np.float32), np.sqrt(np.maximum(s2 / len(psel) - mean ** 2, 1e-12)).astype(np.float32)))
            tz = np.full((K_TOP, len(qsel)), -99.0, np.float32)
            ti = np.zeros((K_TOP, len(qsel)), np.int64)
            for s0 in range(0, len(psel), CH):                         # pass 2
                ii = psel[s0:s0 + CH]
                zz = sum(w * (f(ii) - m[None, :]) / sd[None, :] for f, w, (m, sd) in zip(scorers, wts, stats))
                k = min(K_TOP, len(ii))
                part = np.argpartition(-zz, k - 1, axis=0)[:k]
                cz = np.concatenate([tz, np.take_along_axis(zz, part, 0)], 0)
                ci = np.concatenate([ti, ii[part]], 0)
                kp = np.argpartition(-cz, K_TOP - 1, axis=0)[:K_TOP]
                tz, ti = np.take_along_axis(cz, kp, 0), np.take_along_axis(ci, kp, 0)
            o = np.argsort(-tz, axis=0)
            top_z[qsel], top_i[qsel] = np.take_along_axis(tz, o, 0).T, np.take_along_axis(ti, o, 0).T
            say('%s b2 %s: %d %s pool sides against %d question prototypes (%d encoder(s)%s)' % (
                X.name, s, len(psel), 'black' if black else 'white', len(qsel), len(protos), ', + %.2f NB' % gamma if gamma else ''))
        rows = pool[top_i]                                                           # gid of each kept side
        guard(X.gal_player[X.pid[rows]].all(), '%s b2 %s: every kept side is a game of a gallery player' % (X.name, s))
        guard(((~X.is_b[rows]) == (qb[:, None] != OTHER)).all(), '%s b2 %s: every kept side has the %s colour of its question' % (
            X.name, s, 'other' if OTHER else 'same'))
        X.save('b2_top%s_%s.npz' % (tag_of(), s), rows=rows.reshape(R, Q, K_TOP), z=top_z.reshape(R, Q, K_TOP), pid=q['pid'], n=q['n'], black=q['black'])


def lab_mass(X, rows):
    """sum_i exp(a_ref * score_i - c0_ref) over the labelled candidates of pool sides `rows` (any shape)."""
    P, PB = ip._load_params()
    if not hasattr(X, '_labB'):
        labB = X.load('ens_lab_poolB.npz')
        guard((labB['rows'] == X.poolB).all(), '%s b2: ens_lab_poolB rows are pool B' % X.name)
        lg = PB['a'] * labB['val'][:, :ip.TOPM].astype(np.float64) - PB['c0']
        lg[~np.isfinite(lg)] = -700.0
        pos = np.full(X.N, -1)
        pos[X.poolB] = np.arange(len(X.poolB))
        X._labB = (np.exp(np.clip(lg, -700, 50)).sum(1), pos)
    mass, pos = X._labB
    assert (pos[rows] >= 0).all()
    return mass[pos[rows]]


def evidence(X, top, alpha, beta, c=0.0, stats=None):
    """LLb [R, Q, 10] from a b2_top file."""
    P, _ = ip._load_params()
    rho = P['rho']
    rows, z = top['rows'], top['z'].astype(np.float64)
    R, Q, K = rows.shape
    lab = lab_mass(X, rows)
    e = np.exp(np.clip(alpha * (z - c * z[:, :, K - 1:K]) + beta, -700, 50))
    w = e / (lab + 1.0 + e)
    w[z < -50] = 0.0
    if stats is not None:
        stats.update(wsum=w.sum(2), n50=(w > 0.5).sum(2))
    owner, lG, cG = X.pid[rows], X.y[rows], X.cond[rows]
    LL = np.zeros((R, Q, 10))
    qq = np.broadcast_to(np.arange(R * Q).reshape(R, Q, 1), rows.shape).ravel()
    m = w.ravel() > 1e-4
    qq, ww, ow, lg_, cg_ = qq[m], w.ravel()[m], owner.ravel()[m], lG.ravel()[m], cG.ravel()[m]
    key = (qq * len(X.players) + ow) * 4 + cg_                           # one label per (question, owner, condition)
    uk, inv = np.unique(key, return_inverse=True)
    wg = 1.0 - np.exp(np.bincount(inv, weights=np.log1p(-np.minimum(ww, 1 - 1e-9))))
    first = np.zeros(len(uk), np.int64)
    first[inv] = np.arange(len(inv))
    contrib = np.log1p(wg[:, None] * (rho[cg_[first], lg_[first], :] - 1.0))
    for t in range(10):
        LL.reshape(R * Q, 10)[:, t] = np.bincount(qq[first], weights=contrib[:, t], minlength=R * Q)
    return LL


def load_top(X, s):
    return X.load('b2_top%s_%s.npz' % (tag_of(), s))


def stage_fit(X):
    """(alpha, beta) on calib: cross-entropy of stack (fitted on dev only) + A + B. Validation-gallery config only."""
    from scipy.optimize import minimize
    assert X.name == 'val', 'the fit uses calib labels: validation-gallery config only'
    top = load_top(X, 'calib')
    d = X.draws('calib', R_USE)
    assert (d['pid'] == top['pid']).all()
    lab = d['label']
    LLa = X.load('LL_calib.npz')['LLa'][:R_USE]                          # direction A of the active IDPIPE_TAG
    st = np.load(os.path.join(ip.OUT, 'stack_dev2calib.npz'))['logp'][:R_USE]
    st = st - np.logaddexp.reduce(st, -1, keepdims=True)
    if BASE_B:                                                          # e.g. the same-colour B2 when the other-colour term is fitted
        zb = np.load(os.path.join(X.dir, BASE_B))
        assert (zb['pid'] == top['pid']).all()
        LLa = LLa + zb['LLb'][:R_USE]
        say('fit on top of', BASE_B)

    def ce(lp):
        lp = lp - np.logaddexp.reduce(lp, -1, keepdims=True)
        return float(-np.take_along_axis(lp, lab[..., None], -1).mean())

    f = lambda th: ce(st + LLa + evidence(X, top, th[0], th[1], th[2]))  # noqa: E731
    grid = [(f([a, -a * (1 - c) * 4.0 - 6.0, c]), a, c) for a in (1.5, 3.0, 5.0) for c in (0.0, 0.5, 0.75, 1.0)]
    for v, a, c in sorted(grid)[:5]:
        say('  grid alpha %.1f c %.2f: calib CE %.4f' % (a, c, v))
    v0, a0, c0 = min(grid)
    opt = minimize(f, [a0, -a0 * (1 - c0) * 4.0 - 6.0, c0], method='Nelder-Mead', options=dict(xatol=0.005, fatol=1e-6, maxiter=400))
    stt = {}
    evidence(X, top, opt.x[0], opt.x[1], opt.x[2], stt)
    say('fitted alpha %.4f beta %.4f c %.4f: calib CE %.4f (stack x A alone %.4f) | kept sides with weight: expected %.2f per question, > 0.5: %.2f' % (
        opt.x[0], opt.x[1], opt.x[2], opt.fun, ce(st + LLa), stt['wsum'].mean(), stt['n50'].mean()))
    json.dump(dict(alpha=float(opt.x[0]), beta=float(opt.x[1]), c=float(opt.x[2]), ce_fit=float(opt.fun), ce_stack_A=ce(st + LLa),
                   runs=[os.path.basename(r) for r in runs_of(X)], k_top=K_TOP, gamma_nb=float(os.environ.get('IDB2_GAMMA', 0.0)),
                   top_tag=tag_of(), idpipe_tag=ip.TAG, idpipe_fit=ip.FIT, other_colour=OTHER, base_b=BASE_B,
                   fit='calib draws 0-7, CE of stack(dev-fitted) + A + B2; e = exp(alpha (z - c z_K) + beta)'), open(PFILE, 'w'), indent=1)
    say('wrote', PFILE)


def stage_evid(X, only=None):
    pj = json.load(open(PFILE))
    for s in X.c['sets']:
        if only not in (None, s):
            continue
        if s == 'holdout':
            assert os.environ.get('HOLDOUT_FINAL') == '1', 'holdout is single-use: set HOLDOUT_FINAL=1 for the one final run'
        top = load_top(X, s)
        stt = {}
        LL = evidence(X, top, pj['alpha'], pj['beta'], pj.get('c', 0.0), stt)
        X.save('LLb2%s_%s.npz' % (tag_of(), s), LLb=LL if s != 'test' else LL[0], pid=top['pid'])
        say('%s b2 evid %s (label-free): kept sides with weight: expected %.2f per question, > 0.5: %.2f' % (X.name, s, stt['wsum'].mean(), stt['n50'].mean()))


if __name__ == '__main__':
    cfg, stage = sys.argv[1], sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else None
    X = ip.Ctx(cfg)
    {'top': lambda: stage_top(X, only), 'fit': lambda: stage_fit(X), 'evid': lambda: stage_evid(X, only)}[stage]()
    say('done')
