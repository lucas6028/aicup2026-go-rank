"""rank-017: question-level stacker over per-game sources (pre-registered in logs/trials/rank-017-stacker/notes.md).

Per-question features (any list of questions = flat gids + games per question):
    logp source s : lp (mean per-game logp, centred over the 10 classes, 10) + sd (std of per-game expected level, 1)
    humanSL       : n_scored-weighted mean of mlp_<profile> and top1_<profile> (12)
    hand          : per-question mean of the 7 handfeat.py features
    n             : ln(n games)
Variants: lr_tau (V1, primary), lr_plain (V2), ord_tau (V3). L2 lambda chosen by inner player-grouped CV of the fitting
players only. Scoring only through evalkit.

    python -X utf8 src/stacker.py devcv  --sources cnn_pilot,permove_pilot,hand --variant lr_tau [--drop hand:hd1] [--curve]
                                         [--folds 0,1,2 | --combine] [--out-tag T]   # T: partial_/oof_<config>__T.npz
    python -X utf8 src/stacker.py calib2dev --sources cnn,permove,humansl,hand --variant lr_tau
    python -X utf8 src/stacker.py final  --sources ... --variant ... --tag <config>     # fit dev+calib, freeze, write test csv
    python -X utf8 src/stacker.py holdout --model data/stack/final_<config>.npz --final  # LEADER ONLY, once
    python -X utf8 src/stacker.py leakcheck
    python -X utf8 src/stacker.py selftest
"""
import argparse
import hashlib
import json
import os
import sys
import time

os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit as ek  # noqa: E402
import handfeat  # noqa: E402

ROOT = ek.ROOT
DATA = ek.DATA
STACK = os.path.join(DATA, 'stack')
TRIAL = os.path.join(ROOT, 'logs', 'trials', 'rank-017-stacker')
CALIB_POOL = os.path.join(DATA, 'humansl', 'calib_pool.csv')
CALIB_POOL_SHA = 'e4bf4c366b29af5795e9e50669ceea54af4442484b1145b120e1d69e3affb1f6'
SAMPLE_SUB = os.path.normpath(os.path.join(ROOT, '..', 'Go_Dataset', 'task2_tests', 'sample_submission_rank.csv'))
K = ek.K
LEVELS = ek.LEVELS
LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)
LAMBDA_GRID = {'pool_tau': (1e-3, 1e-2, 1e-1, 1.0, 10.0)}   # amendment S1: shrinkage toward the pool needs larger lambda
N_REF = 12.5
OPT = dict(maxiter=500, maxcor=20, ftol=1e-9, gtol=1e-5)   # L-BFGS-B options (numerical only; loosened 14:15, see notes)
LAST_FIT = {}

# source name -> kind, file per split ('{split}' in dev/calib/holdout/test), array key
SOURCES = {
    'cnn_pilot': dict(kind='logp', key='logp', agg='meanlogp', files={'dev': 'data/preds/cnn_v2/pilot/pilot_dev_core.npz'}),
    'permove_pilot': dict(kind='logp', key='logp', agg='sumlogp', files={'dev': 'data/preds/permove/pilot/pilot_dev.npz'}),
    # A3: cnn / permove = per-game average of the members' logp, renormalised (members added with --member)
    'cnn': dict(kind='logp', key='logp', agg='meanlogp', members=['data/preds/cnn_v2/cnn_v2_{split}.npz']),
    'permove': dict(kind='logp', key='logp', agg='sumlogp', members=['data/preds/permove/permove_{split}.npz']),
    # A5: rank-019 model scored on the OPPONENT's moves; a separate logp source (not averaged into permove). Its logp is
    # not a calibrated posterior of the target's level, so it has no own aggregation and is not part of the no-fit pool.
    'permove_opp': dict(kind='logp', key='logp', agg=None, members=['data/preds/permove/permove_pc_opp_{split}.npz']),
    # rank-032: the rank-013 CNNs read from the OPPONENT's side (src/cnn_v2/infer_opp.py); a logp source like permove_opp
    # (not a posterior of the target's level: no own aggregation, not part of the no-fit pool). A new source name, so
    # no frozen model or cached feature refers to it.
    'cnn_opp': dict(kind='logp', key='logp', agg=None, members=['data/preds/cnn_v2/cnn_v2_opp_{split}.npz',
                                                                'data/preds/cnn_v2b/cnn_v2b_opp_{split}.npz']),
    # weighted per-game features: per block (column prefix, weight column, optional column-prefix filter);
    # per question = weight-weighted mean of the block's columns
    'humansl': dict(kind='wfeat', files='data/humansl/humansl_{split}.npz',
                    blocks=[('', 'n_scored', ('mlp_', 'top1_'))]),
    # A6 lever 1: the humanSL recipe on the OPPONENT's moves; a separate source in the humanSL form
    'humansl_opp': dict(kind='wfeat', files='data/humansl/humansl_opp_{split}.npz',
                        blocks=[('', 'n_scored', ('mlp_', 'top1_'))]),
    'engine': dict(kind='wfeat', files='data/engine/engine_{split}.npz',
                   blocks=[('own_', 'own_n_scored', None), ('opp_', 'opp_n_scored', None)],
                   include_weight=True),   # A3: own 10 + opp 10 (n_scored also enters as a weighted mean)
    # A12 L1: the 8-visit engine; same forms as engine / spread, different files (new sources, the 1-visit ones unchanged)
    'engine8': dict(kind='wfeat', files='data/engine8/engine8_{split}.npz',
                    blocks=[('own_', 'own_n_scored', None), ('opp_', 'opp_n_scored', None)],
                    include_weight=True),
    'hand': dict(kind='hand'),
    # A8: question-level robust / tail statistics (src/spreadfeat.py) from humanSL logp_move, engine moves, cnn_v2 E;
    # members = its input files, so the frozen model records their SHA-256
    'spread': dict(kind='spread', members=['data/humansl/humansl_{split}.npz', 'data/engine/engine_{split}_moves.npz',
                                           'data/preds/cnn_v2/cnn_v2_{split}.npz']),
    'spread8': dict(kind='spread', members=['data/humansl/humansl_{split}.npz', 'data/engine8/engine8_{split}_moves.npz',
                                            'data/preds/cnn_v2/cnn_v2_{split}.npz']),
}


def source_files(name, split):
    """All files of a source on a split (logp sources may have several members, A3; hand = its feature cache)."""
    if SOURCES[name]['kind'] == 'hand':
        return [handfeat.path(split)]
    if 'members' in SOURCES[name]:
        return [os.path.join(ROOT, m.format(split=split)) for m in SOURCES[name]['members']]
    return [source_file(name, split)]


def file_record(name, split):
    """[[relpath, sha256], ...] of a source's files on a split, or None if any member is missing."""
    fs = source_files(name, split)
    if not all(os.path.exists(f) for f in fs):
        return None
    return [[os.path.relpath(f, ROOT), sha256(f)] for f in fs]


def source_file(name, split):
    if 'members' in SOURCES[name]:
        m = source_files(name, split)
        assert len(m) == 1, 'multi-member source: use source_files'
        return m[0]
    f = SOURCES[name]['files']
    p = f.get(split) if isinstance(f, dict) else f.format(split=split)
    if p is None:
        raise FileNotFoundError('source %s has no %s file' % (name, split))
    return os.path.join(ROOT, p)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- per-game tables
_tab = {}


def game_table(name, split):
    """(sorted gid, per-game array, column names) for a source on a split (wfeat: layout in _layout)."""
    key = (name, split)
    if key in _tab:
        return _tab[key]
    kind = SOURCES[name]['kind']
    lay = None
    if kind == 'hand':
        z = handfeat.load('test' if split == 'test' else split)
        gid, a, names = z['gid'], z['feat'].astype(np.float64), ['hand:' + str(x) for x in z['names']]
    elif kind == 'logp':
        mem = []
        for f in source_files(name, split):
            z = np.load(f)
            g = np.asarray(z['gid'], np.int64)
            a = np.asarray(z[SOURCES[name]['key']], np.float64)
            assert a.shape == (len(g), K), f
            if len(np.unique(g)) != len(g):
                raise ValueError('%s: duplicate gids' % f)
            o = np.argsort(g)
            mem.append((g[o], a[o]))
        if len(mem) == 1:
            gid, a = mem[0]
        else:   # A3: average the members' per-game logp on their common gids, then renormalise
            gid = mem[0][0]
            for g, _ in mem[1:]:
                gid = np.intersect1d(gid, g)
            a = np.mean([m[1][np.searchsorted(m[0], gid)] for m in mem], axis=0)
            a = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
        names = None
    else:
        z = np.load(source_file(name, split))
        gid = np.asarray(z['gid'], np.int64)
        if kind == 'wfeat':   # wfeat: per block the weight column, then its value columns; values with weight 0 are set to 0
            fn = [str(x) for x in z['feat_names']]
            f = np.asarray(z['feat'], np.float64)
            parts, names, lay, j = [], [], [], 0
            for pre, wname, filt in SOURCES[name]['blocks']:
                cols = [i for i, x in enumerate(fn) if x.startswith(pre) and x != 'n_own_total'
                        and (x != wname or SOURCES[name].get('include_weight', False))
                        and (filt is None or any(x.startswith(pre + q) for q in filt))]
                w = f[:, fn.index(wname)]
                v = f[:, cols].copy()
                v[w <= 0] = 0.0
                if not np.isfinite(w).all() or (w < 0).any():
                    raise ValueError('%s %s: bad weights in %s' % (name, split, wname))
                parts += [w[:, None], v]
                lay.append((j, list(range(j + 1, j + 1 + len(cols)))))
                j += 1 + len(cols)
                names += ['%s:%s' % (name, fn[i]) for i in cols]
            a = np.column_stack(parts)
    if not np.isfinite(a).all():
        raise ValueError('%s %s: non-finite values in %d games' % (name, split, int((~np.isfinite(a).all(1)).sum())))
    if len(np.unique(gid)) != len(gid):
        raise ValueError('%s %s: duplicate gids' % (name, split))
    o = np.argsort(gid)
    _tab[key] = (gid[o], a[o], names)
    _layout[key] = lay
    return _tab[key]


_layout = {}


def _lookup(sg, need, what):
    pos = np.searchsorted(sg, need)
    pos[pos >= len(sg)] = 0
    miss = sg[pos] != need
    if miss.any():
        u = np.unique(need[miss])
        raise KeyError('%s: %d needed gids missing (e.g. %s)' % (what, len(u), u[:5]))
    return pos


_spread_tables = {}


def _spread(split, name='spread'):
    import spreadfeat
    if (name, split) not in _spread_tables:
        files = dict(zip(('humansl', 'engine_moves', 'cnn'), SOURCES[name]['members']))
        _spread_tables[(name, split)] = spreadfeat.Tables(split, files)
    return spreadfeat, _spread_tables[(name, split)]


def block(name, split, gids, n):
    """Feature block [Q, F_s] and names for questions given as flat gids + games per question n."""
    if SOURCES[name]['kind'] == 'spread':
        sf, t = _spread(split, name)
        x, nm = sf.question_features(split, gids, n, t)
        return x, ['%s:%s' % (name, v) for v in nm]
    sg, a, names = game_table(name, split)
    rows = a[_lookup(sg, gids, '%s/%s' % (name, split))]
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    kind = SOURCES[name]['kind']
    if kind == 'logp':
        m = np.add.reduceat(rows, starts, axis=0) / n[:, None]
        m = m - m.mean(1, keepdims=True)
        p = np.exp(rows - rows.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        e = p @ np.arange(K, dtype=float)
        e1 = np.add.reduceat(e, starts) / n
        e2 = np.add.reduceat(e * e, starts) / n
        sd = np.sqrt(np.maximum(e2 - e1 * e1, 0))
        return np.column_stack([m, sd]), ['%s:lp_%s' % (name, lv) for lv in LEVELS] + ['%s:sd' % name]
    if kind == 'wfeat':
        out = []
        for wi, ci in _layout[(name, split)]:
            w = rows[:, wi]
            sw = np.add.reduceat(w, starts)
            if (sw <= 0).any():
                raise ValueError('%s: question with no scored move' % name)
            out.append(np.add.reduceat(rows[:, ci] * w[:, None], starts, axis=0) / sw[:, None])
        return np.column_stack(out), names
    return np.add.reduceat(rows, starts, axis=0) / n[:, None], names


def _lsm(z):
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


def nofit_logp(sources, split, gids, n):
    """Amendment S1 reference: sum over logp sources of each source's own question logp (owner's aggregation,
    log-softmax renormalised), nothing fitted."""
    n = np.asarray(n, np.int64)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    tot = 0.0
    used = []
    for s in sources:
        if SOURCES[s]['kind'] != 'logp' or SOURCES[s].get('agg') is None:
            continue
        sg, a, _ = game_table(s, split)
        rows = a[_lookup(sg, np.asarray(gids, np.int64), '%s/%s' % (s, split))]
        q = np.add.reduceat(rows, starts, axis=0)
        if SOURCES[s]['agg'] == 'meanlogp':
            q = q / n[:, None]
        tot = tot + _lsm(q)
        used.append(s)
    assert used, 'no-fit pool needs at least one logp source'
    return _lsm(tot), used


FEATCACHE = True   # cache question features on disk (identical results; key = sources, split, questions, file signatures)


def _feat_key(sources, split, gids, n):
    sig = []
    for s in sources:
        for f in source_files(s, split):
            st_ = os.stat(f)
            sig.append([os.path.relpath(f, ROOT), st_.st_size, st_.st_mtime_ns])
    h = hashlib.sha256(json.dumps([list(sources), split, sig]).encode())
    h.update(np.ascontiguousarray(gids, np.int64).tobytes())
    h.update(np.ascontiguousarray(n, np.int64).tobytes())
    return h.hexdigest()


def features(sources, split, gids, n):
    n = np.asarray(n, np.int64)
    assert n.min() >= 1 and n.sum() == len(gids)
    if FEATCACHE:
        key = _feat_key(sources, split, gids, n)
        cp = os.path.join(STACK, 'featcache', '%s_%s.npz' % (split, key[:24]))
        if os.path.exists(cp):
            z = np.load(cp, allow_pickle=False)
            if str(z['key']) == key:
                return z['X'], [str(x) for x in z['names']]
        X, names = _features(sources, split, gids, n)
        os.makedirs(os.path.dirname(cp), exist_ok=True)
        np.savez(cp, X=X, names=np.array(names), key=np.array(key))
        return X, names
    return _features(sources, split, gids, n)


def _features(sources, split, gids, n):
    Xs, names = [], []
    for s in sources:
        x, nm = block(s, split, np.asarray(gids, np.int64), n)
        Xs.append(x)
        names += nm
    Xs.append(np.log(n)[:, None].astype(float))
    names.append('n:ln_n')
    return np.column_stack(Xs), names


# ----------------------------------------------------------------------------- question sets
def calib_draws(R=200, seed=0):
    assert sha256(CALIB_POOL) == CALIB_POOL_SHA, 'canonical calib pool changed'
    cp = pd.read_csv(CALIB_POOL, dtype={'player_id': str})
    gp = cp.groupby('player_id')
    assert gp['colour'].nunique().max() == 1 and gp['level'].nunique().max() == 1
    gt = ek.games_table().set_index('gid')
    assert (gt.loc[cp.gid, 'player_id'].to_numpy() == cp.player_id.to_numpy()).all()
    assert (gt.loc[cp.gid, 'color'].to_numpy() == cp.colour.to_numpy()).all()
    assert (gt.loc[cp.gid, 'level'].to_numpy() == cp.level.to_numpy()).all()
    lv = {p: LEVELS.index(l) for p, l in gp['level'].first().items()}
    gb = {p: np.sort(g.to_numpy(np.int64)) for p, g in gp['gid']}
    return ek.draws_for_players(lv, gb, R=R, seed=seed)


def qset_from_draws(draws, split, sources, name):
    """Rows of all draws (r-major): X, names, y, n, pid, r."""
    R, Q = draws['n'].shape
    n = draws['n'].ravel()
    X, names = features(sources, split, draws['gids'], n)
    return dict(X=X, names=names, y=draws['label'].ravel().astype(np.int64), n=n.astype(float),
                pid=draws['pid'].ravel().astype(str), r=np.repeat(np.arange(R), Q), R=R, Q=Q, name=name, split=split)


def test_questions():
    t = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['gid', 'question_id', 'test_split', 'num_games', 'k'])
    sub = pd.read_csv(SAMPLE_SUB)
    t = t.sort_values(['question_id', 'k'])
    grp = t.groupby('question_id', sort=False)
    qinfo = grp.agg(test_split=('test_split', 'first'), num_games=('num_games', 'first'), cnt=('gid', 'size'))
    assert (qinfo.num_games == qinfo.cnt).all(), 'num_games != games per question'
    qinfo = qinfo.loc[sub.question_id]
    gids = np.concatenate([grp.get_group(q).gid.to_numpy(np.int64) for q in qinfo.index])
    return qinfo.reset_index(), gids, qinfo.cnt.to_numpy(np.int64)


# ----------------------------------------------------------------------------- models
def _torch():
    import torch
    torch.set_num_threads(2)
    return torch


def _unpack(theta, F, variant, torch):
    if variant == 'ord_tau':
        w = theta[:F]
        th0 = theta[F:F + 1]
        d = theta[F + 1:F + K - 1]
        a = theta[F + K - 1]
        return w, torch.cat([th0, th0 + torch.cumsum(torch.exp(d), 0)]), a
    W = theta[:F * K].reshape(F, K)
    b = theta[F * K:F * K + K]
    a = theta[F * K + K] if variant in ('lr_tau', 'pool_tau') else None
    return W, b, a


def _logprob(theta, X, ln_n, variant, torch, O=None):
    F = X.shape[1]
    W, b, a = _unpack(theta, F, variant, torch)
    lin = X @ W
    if variant == 'pool_tau':   # log-linear pool of the sources' own (raw, centred) mean logp + penalised correction
        lin = lin + torch.einsum('nsk,s->nk', O, theta[F * K + K + 1:])
    if a is not None:
        tau = torch.exp(a * ln_n)
        lin = lin * (tau[:, None] if lin.dim() == 2 else tau)
    if variant == 'ord_tau':
        cdf = torch.sigmoid(b[None, :] - lin[:, None])
        z = torch.zeros(len(X), 1, dtype=cdf.dtype)
        full = torch.cat([z, cdf, z + 1], 1)
        p = torch.clamp(full[:, 1:] - full[:, :-1], min=1e-15)
        lp = torch.log(p)
        return lp - torch.logsumexp(lp, 1, keepdim=True), W
    return torch.log_softmax(lin + b, 1), W


def n_params(F, variant, S=0):
    if variant == 'ord_tau':
        return F + (K - 1) + 1
    return F * K + K + (1 if variant in ('lr_tau', 'pool_tau') else 0) + (S if variant == 'pool_tau' else 0)


def init_theta(F, variant, S=0):
    t = np.zeros(n_params(F, variant, S))
    if variant == 'pool_tau':
        t[F * K + K + 1:] = 1.0
    if variant == 'ord_tau':
        t[F] = -4.5
        t[F + 1:F + K - 1] = 0.0
    return t


def fit(X, y, n, variant, lam, theta0=None, maxiter=2000, O=None):
    """X standardised (O: raw pooled logp blocks [N,S,10] for pool_tau). Returns theta (float64)."""
    from scipy.optimize import minimize
    torch = _torch()
    Xt = torch.from_numpy(np.ascontiguousarray(X, np.float64))
    Ot = None if O is None else torch.from_numpy(np.ascontiguousarray(O, np.float64))
    yt = torch.from_numpy(np.asarray(y, np.int64))
    lt = torch.from_numpy(np.log(np.asarray(n, float) / N_REF))
    F = X.shape[1]

    def f(th):
        t = torch.tensor(th, dtype=torch.float64, requires_grad=True)
        lp, W = _logprob(t, Xt, lt, variant, torch, Ot)
        loss = -lp[torch.arange(len(yt)), yt].mean() + 0.5 * lam * (W ** 2).sum()
        loss.backward()
        return float(loss), t.grad.numpy().astype(np.float64)

    th = init_theta(F, variant, 0 if O is None else O.shape[1]) if theta0 is None else theta0
    res = minimize(f, th, jac=True, method='L-BFGS-B', options=dict(OPT, maxiter=min(maxiter, OPT['maxiter'])))
    LAST_FIT.update(nit=res.nit, nfev=res.nfev, fun=float(res.fun), ok=bool(res.success))
    return res.x


def predict(theta, X, n, variant, O=None):
    torch = _torch()
    with torch.no_grad():
        lp, _ = _logprob(torch.from_numpy(theta), torch.from_numpy(np.ascontiguousarray(X, np.float64)),
                         torch.from_numpy(np.log(np.asarray(n, float) / N_REF)), variant, torch,
                         None if O is None else torch.from_numpy(np.ascontiguousarray(O, np.float64)))
    return lp.numpy()


def pool_index(names):
    """[S,10] column indices of each logp source's lp block (for pool_tau)."""
    srcs = [nm.split(':')[0] for nm in names if nm.endswith(':lp_D')]
    return np.array([[names.index('%s:lp_%s' % (s, lv)) for lv in LEVELS] for s in srcs], int).reshape(-1, K)


def _O(X, pidx):
    return None if pidx is None or len(pidx) == 0 else X[:, pidx]


def alpha_of(theta, F, variant):
    if variant in ('lr_tau', 'pool_tau'):
        return float(theta[F * K + K])
    if variant == 'ord_tau':
        return float(theta[F + K - 1])
    return 0.0


def standardiser(X):
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-12] = 1.0
    return mu, sd


def strat_player_folds(pids, labels, k, seed):
    """{player_id: fold}, level-stratified."""
    u = pd.DataFrame({'pid': pids, 'y': labels}).drop_duplicates('pid').sort_values('pid')
    rng = np.random.default_rng(seed)
    out = {}
    for lv in range(K):
        p = u.pid[u.y == lv].to_numpy()
        p = p[rng.permutation(len(p))]
        for i, x in enumerate(p):
            out[x] = i % k
    return out


def choose_lambda(X, y, n, pid, r, variant, inner_k=3, seed=1, pidx=None):
    """Inner player-grouped CV (every 4th draw) -> lambda with the lowest out-of-fold CE; plus the CE table."""
    sel = (r % 4) == 0
    X, y, n, pid = X[sel], y[sel], n[sel], pid[sel]
    fo = strat_player_folds(pid, y, inner_k, seed)
    fold = np.array([fo[p] for p in pid])
    ce = {}
    warm = {}
    for lam in sorted(LAMBDA_GRID.get(variant, LAMBDAS), reverse=True):
        tot = 0.0
        for j in range(inner_k):
            tr, va = fold != j, fold == j
            mu, sd = standardiser(X[tr])
            th = fit((X[tr] - mu) / sd, y[tr], n[tr], variant, lam, warm.get(j), O=_O(X[tr], pidx))
            warm[j] = th
            lp = predict(th, (X[va] - mu) / sd, n[va], variant, _O(X[va], pidx))
            tot += -lp[np.arange(va.sum()), y[va]].sum()
        ce[lam] = tot / len(y)
    return min(ce, key=ce.get), ce


def fit_full(X, y, n, pid, r, variant, pidx=None):
    """Standardise on the fitting rows, choose lambda by inner CV, refit on all rows. Returns a model dict."""
    pidx = pidx if variant == 'pool_tau' else None
    lam, ce = choose_lambda(X, y, n, pid, r, variant, pidx=pidx)
    grid = LAMBDA_GRID.get(variant, LAMBDAS)
    if lam in (min(grid), max(grid)):
        print('  NOTE: lambda %g is at the grid boundary %s' % (lam, grid), flush=True)
    mu, sd = standardiser(X)
    th = fit((X - mu) / sd, y, n, variant, lam, O=_O(X, pidx))
    return dict(theta=th, mu=mu, sd=sd, lam=lam, ce=ce, variant=variant, alpha=alpha_of(th, X.shape[1], variant),
                pidx=pidx, beta=(th[X.shape[1] * K + K + 1:] if pidx is not None else None))


def apply(model, X, n):
    return predict(model['theta'], (X - model['mu']) / model['sd'], n, model['variant'], _O(X, model.get('pidx')))


# ----------------------------------------------------------------------------- experiments
def _cols(names, drop):
    drop = drop or []
    keep = [i for i, nm in enumerate(names) if not any(nm == d or nm.startswith(d + ':') or nm.split(':')[0] == d
                                                       for d in drop)]
    return np.array(keep), [names[i] for i in keep]


def log_eval(row):
    os.makedirs(TRIAL, exist_ok=True)
    p = os.path.join(TRIAL, 'dev_evals.tsv')
    new = not os.path.exists(p)
    with open(p, 'a', encoding='utf-8') as f:
        if new:
            f.write('\t'.join(row.keys()) + '\n')
        f.write('\t'.join(str(v) for v in row.values()) + '\n')


def _summ(res):
    b, e, a = res['balanced'], res['expscore'], res['argmax']
    return dict(balanced='%.4f' % b['mean'], bal_se='%.4f' % b['se'], expscore='%.4f' % e['mean'],
                exp_se='%.4f' % e['se'], argmax='%.4f' % a['mean'],
                per_level=' '.join('%.3f' % v for v in b['per_level']))


def curve_sets(sources):
    return {k: (ek.make_draws('dev', fixed_n=k), None) for k in ek.CURVE_N}


def _fold_job(job):
    """One outer fold (top-level so a spawn worker can run it): fit on the fold's training rows, predict its rows."""
    f, Xtr, ytr, ntr, ptr, rtr, variant, pidx, Xte, nte, cur = job
    m = fit_full(Xtr, ytr, ntr, ptr, rtr, variant, pidx)
    return f, m['lam'], m['alpha'], m['beta'], apply(m, Xte, nte), {nn: apply(m, xc, nc) for nn, (xc, nc) in cur.items()}


WORKERS = 1   # outer folds fitted in parallel processes (numerical results identical; --workers)


FOLDS = None      # --folds 0,1,2: fit only these outer folds and store them (chunked run; nothing scored or logged)
COMBINE = False   # --combine: load the stored folds (all k must exist), score once, log once
OUT_TAG = ''      # --out-tag: devcv's partial / oof files get the suffix __<tag> and refuse to overwrite (rank-028)


def devcv_paths(sources, variant, drop=None):
    """(partial chunk file, out-of-fold file) of a devcv config; without --out-tag the names used since rank-017."""
    cfg = '%s|%s%s' % (variant, '+'.join(sources), ('|-' + ',-'.join(drop)) if drop else '')
    tag = cfg.replace('|', '__').replace('+', '-').replace(',', '').replace(':', '_') + ('__' + OUT_TAG if OUT_TAG else '')
    return os.path.join(STACK, 'partial_%s.npz' % tag), os.path.join(STACK, 'oof_%s.npz' % tag)


def _refuse_tagged(part, oofp):
    """--out-tag only: never overwrite a tagged oof file or an already stored fold."""
    if os.path.exists(oofp):
        raise FileExistsError('--out-tag %s: %s exists; refusing to overwrite' % (OUT_TAG, os.path.basename(oofp)))
    if FOLDS is not None and not COMBINE and os.path.exists(part):
        have = [f for f in FOLDS if 'pred_%d' % f in np.load(part, allow_pickle=False).files]
        if have:
            raise FileExistsError('--out-tag %s: folds %s already stored in %s' % (OUT_TAG, have, os.path.basename(part)))


def devcv(sources, variant, drop=None, curve=False, stage='P', k=5, note=''):
    t0 = time.time()
    part, oofp = devcv_paths(sources, variant, drop)
    if OUT_TAG:
        _refuse_tagged(part, oofp)
        note = ('%s [out-tag %s]' % (note, OUT_TAG)).strip()
    d = ek.make_draws('dev')
    qs = qset_from_draws(d, 'dev', sources, 'dev')
    cols, names = _cols(qs['names'], drop)
    X = qs['X'][:, cols]
    folds = ek.player_folds('dev', k, 0).set_index('player_id').fold
    fold = folds.reindex(qs['pid']).to_numpy()
    assert not np.isnan(fold.astype(float)).any()
    curves = {}
    if curve:
        for nn in ek.CURVE_N:
            dc = ek.make_draws('dev', fixed_n=nn)
            qc = qset_from_draws(dc, 'dev', sources, 'dev_n%d' % nn)
            curves[nn] = (dc, qc, np.zeros((len(qc['y']), K)), folds.reindex(qc['pid']).to_numpy())
    oof = np.full((len(qs['y']), K), np.nan)
    lams, alphas, betas = [None] * k, [None] * k, [None] * k
    jobs = []
    xsha = hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
    run_folds = range(k) if (FOLDS is None or COMBINE) else FOLDS
    for f in (range(k) if COMBINE else run_folds):
        tr, te = fold != f, fold == f
        fit_p, ev_p = np.unique(qs['pid'][tr]), np.unique(qs['pid'][te])
        ek.assert_no_leak(fit_p, 'dev', allow_dev=True, eval_ids=ev_p)
        assert not (set(fit_p) & set(ev_p))
        cur = {nn: (qc['X'][:, cols][fc == f], qc['n'][fc == f]) for nn, (dc, qc, oc, fc) in curves.items()}
        jobs.append((f, X[tr], qs['y'][tr], qs['n'][tr], qs['pid'][tr], qs['r'][tr], variant, pool_index(names),
                     X[te], qs['n'][te], cur))
    if COMBINE:
        z = np.load(part, allow_pickle=False)
        assert str(z['xsha']) == xsha, 'features differ from the stored chunks'
        results = []
        for f in range(k):
            assert 'pred_%d' % f in z.files, 'fold %d not stored yet' % f
            pc = {}
            for nn in curves:
                assert 'cur_%d_%d' % (nn, f) in z.files, 'curve n=%d of fold %d not stored (chunks run without --curve?)' % (nn, f)
                pc[nn] = z['cur_%d_%d' % (nn, f)]
            results.append((f, float(z['lam_%d' % f]), float(z['alpha_%d' % f]), None, z['pred_%d' % f], pc))
        print('  combined %d stored folds from %s (features sha %s)' % (k, os.path.basename(part), xsha[:12]))
    elif WORKERS > 1:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=WORKERS, mp_context=mp.get_context('spawn')) as ex:
            results = list(ex.map(_fold_job, jobs))
    else:
        results = [_fold_job(j) for j in jobs]
    if FOLDS is not None and not COMBINE:   # chunk: store and stop (nothing scored, nothing logged)
        old = dict(np.load(part, allow_pickle=False)) if os.path.exists(part) else {}
        if old:
            assert str(old['xsha']) == xsha, 'features differ from earlier chunks'
        for f, lam, alpha, beta, pte, pcur in results:
            old['pred_%d' % f], old['lam_%d' % f], old['alpha_%d' % f] = pte, lam, alpha
            for nn, pc in pcur.items():
                old['cur_%d_%d' % (nn, f)] = pc
        old['xsha'] = np.array(xsha)
        np.savez(part, **old)
        print('  stored folds %s in %s (%.0f s); run --combine when all %d folds are stored' % (
            [r[0] for r in results], os.path.basename(part), time.time() - t0, k))
        return None, None
    for f, lam, alpha, beta, pte, pcur in results:
        lams[f], alphas[f], betas[f] = lam, alpha, beta
        oof[fold == f] = pte
        for nn, (dc, qc, oc, fc) in curves.items():
            oc[fc == f] = pcur[nn]
    assert np.isfinite(oof).all()
    res = ek.evaluate_questions(oof.reshape(qs['R'], qs['Q'], K), 'dev', d)
    cfg = '%s|%s%s' % (variant, '+'.join(sources), ('|-' + ',-'.join(drop)) if drop else '')
    print(ek.format_result(res, 'devcv ' + cfg))
    print('  lambda per fold %s | alpha %s | F=%d | %.0f s' % (lams, ['%.2f' % a for a in alphas], len(names),
                                                             time.time() - t0))
    if betas and betas[0] is not None:
        print('  beta per fold (sources %s): %s' % ([names[i[0]].split(':')[0] for i in pool_index(names)],
                                                   [np.round(b, 3).tolist() for b in betas]))
    row = dict(time=time.strftime('%m-%d %H:%M'), stage=stage, fit='devcv', config=cfg, **_summ(res),
               lam=','.join('%g' % x for x in lams), alpha=','.join('%.2f' % a for a in alphas), F=len(names), note=note)
    cres = {}
    for nn, (dc, qc, oc, fc) in curves.items():
        cres[nn] = ek.evaluate_questions(oc.reshape(qc['R'], qc['Q'], K), 'dev', dc)
    if cres:
        row['curve'] = ' '.join('n%d=%.4f/%.4f' % (nn, r['balanced']['mean'], r['expscore']['mean'])
                                for nn, r in cres.items())
        print('  curve (balanced/expscore):', row['curve'])
    log_eval(row)
    os.makedirs(STACK, exist_ok=True)
    np.savez_compressed(oofp, oof=oof.reshape(qs['R'], qs['Q'], K), names=np.array(names))
    return res, row


def nofit_eval(sources, split='dev', stage='P', note=''):
    d = ek.make_draws('dev')
    R, Q = d['n'].shape
    lp, used = nofit_logp(sources, 'dev', d['gids'], d['n'].ravel())
    res = ek.evaluate_questions(lp.reshape(R, Q, K), 'dev', d)
    y = d['label'].ravel()
    ce = -lp[np.arange(len(y)), y].mean()
    cfg = 'nofit_pool|' + '+'.join(used)
    print(ek.format_result(res, cfg))
    print('  per-question CE %.4f (aggs %s)' % (ce, [SOURCES[s]['agg'] for s in used]))
    log_eval(dict(time=time.strftime('%m-%d %H:%M'), stage=stage, fit='nofit', config=cfg, **_summ(res), lam='-',
                  alpha='-', F=0, note=(note + ' CE %.4f' % ce).strip()))
    return res


def calib_set(sources):
    return qset_from_draws(calib_draws(), 'calib', sources, 'calib')


def check_calib_coverage(sources):
    cp = pd.read_csv(CALIB_POOL)
    need = np.unique(cp.gid.to_numpy(np.int64))
    for s in sources:
        if SOURCES[s]['kind'] == 'spread':
            sf, t = _spread('calib', s)
            for nm, sg in (('humansl', t.h_gid), ('engine moves', t.e_gid), ('cnn', t.c_gid)):
                _lookup(sg, need, 'canonical calib pool in spread/%s' % nm)
            continue
        sg, _, _ = game_table(s, 'calib')
        _lookup(sg, need, 'canonical calib pool in %s' % s)
    return True


def calib2dev(sources, variant, drop=None, stage='F', note=''):
    t0 = time.time()
    check_calib_coverage(sources)
    qc = calib_set(sources)
    cols, names = _cols(qc['names'], drop)
    ek.assert_no_leak(np.unique(qc['pid']), 'dev')               # calib players: no dev, no holdout
    ek.assert_no_leak(np.unique(calib_draws()['gids']), 'dev')
    d = ek.make_draws('dev')
    qd = qset_from_draws(d, 'dev', sources, 'dev')
    assert qd['names'] == qc['names']
    assert not (set(qc['pid']) & set(qd['pid']))
    m = fit_full(qc['X'][:, cols], qc['y'], qc['n'], qc['pid'], qc['r'], variant, pool_index(names))
    pr = apply(m, qd['X'][:, cols], qd['n'])
    res = ek.evaluate_questions(pr.reshape(qd['R'], qd['Q'], K), 'dev', d)
    cfg = '%s|%s%s' % (variant, '+'.join(sources), ('|-' + ',-'.join(drop)) if drop else '')
    print(ek.format_result(res, 'calib2dev ' + cfg))
    print('  lambda %g | alpha %.2f | beta %s | F=%d | %.0f s' % (m['lam'], m['alpha'], m['beta'], len(names),
                                                             time.time() - t0))
    row = dict(time=time.strftime('%m-%d %H:%M'), stage=stage, fit='calib2dev', config=cfg, **_summ(res),
               lam='%g' % m['lam'], alpha='%.2f' % m['alpha'], F=len(names), note=note)
    log_eval(row)
    return res, row


def final(sources, variant, tag, drop=None, write_test=True):
    """(c): fit on dev + calib draws, freeze, write the test candidate."""
    if variant == 'nofit_pool':   # nothing to fit; freeze the definition and the source files
        used = [s for s in sources if SOURCES[s]['kind'] == 'logp' and SOURCES[s].get('agg') is not None]
        files = freeze_files(used)
        out = os.path.join(STACK, 'final_%s.npz' % tag)
        np.savez(out, variant=variant, sources=np.array(used), aggs=np.array([SOURCES[s]['agg'] for s in used]),
                 files=json.dumps(files), members=json.dumps(members_of(used)))
        print('final %s: no-fit pool of %s -> %s' % (tag, used, out))
        if write_test:
            write_candidate(out, tag)
        return out
    check_calib_coverage(sources)
    qd = qset_from_draws(ek.make_draws('dev'), 'dev', sources, 'dev')
    qc = calib_set(sources)
    assert qd['names'] == qc['names']
    cols, names = _cols(qd['names'], drop)
    X = np.vstack([qd['X'], qc['X']])[:, cols]
    y = np.concatenate([qd['y'], qc['y']])
    n = np.concatenate([qd['n'], qc['n']])
    pid = np.concatenate([qd['pid'], qc['pid']])
    r = np.concatenate([qd['r'], qc['r']])
    ek.assert_no_leak(np.unique(pid), 'holdout', allow_dev=True)
    ek.assert_no_leak(np.unique(np.concatenate([ek.make_draws('dev')['gids'], calib_draws()['gids']])), 'holdout',
                      allow_dev=True)
    m = fit_full(X, y, n, pid, r, variant, pool_index(names))
    files = freeze_files(sources)
    out = os.path.join(STACK, 'final_%s.npz' % tag)
    np.savez(out, theta=m['theta'], mu=m['mu'], sd=m['sd'], lam=m['lam'], alpha=m['alpha'], variant=variant,
             pidx=(m['pidx'] if m['pidx'] is not None else np.zeros((0, K), int)),
             sources=np.array(sources), drop=np.array(drop or [], dtype=str), names=np.array(names), cols=cols,
             files=json.dumps(files), members=json.dumps(members_of(sources)), n_fit_rows=len(y),
             n_fit_players=len(np.unique(pid)))
    print('final %s: lambda %g alpha %.2f F=%d, fitted on %d rows of %d players -> %s' % (
        tag, m['lam'], m['alpha'], len(names), len(y), len(np.unique(pid)), out))
    if write_test:
        write_candidate(out, tag)
    return out


FREEZE_SPLITS = ('dev', 'calib', 'test', 'holdout')


def freeze_files(sources):
    """SHA-256 of every source file per split at freeze time (A13.2: refuse unless EVERY file of every source exists
    on dev, calib, test AND holdout; hand = its feature cache)."""
    out = {}
    for s in sources:
        out[s] = {}
        for sp in FREEZE_SPLITS:
            rec = file_record(s, sp)
            if rec is None:
                miss = [f for f in source_files(s, sp) if not os.path.exists(f)]
                raise FileNotFoundError('A13.2 freeze refused: source %s, %s file(s) missing: %s' % (s, sp, miss))
            out[s][sp] = rec
    return out


def members_of(sources):
    return {s: list(SOURCES[s]['members']) for s in sources if 'members' in SOURCES[s]}


def _restore_members(z):
    if 'members' in z.files:
        for s, mem in json.loads(str(z['members'])).items():
            SOURCES[s]['members'] = list(mem)


def load_model(path):
    z = np.load(path, allow_pickle=False)
    _restore_members(z)
    if str(z['variant']) == 'nofit_pool':
        assert [SOURCES[s]['agg'] for s in z['sources']] == [str(a) for a in z['aggs']]
        return dict(variant='nofit_pool', sources=[str(s) for s in z['sources']], files=json.loads(str(z['files'])))
    return dict(theta=z['theta'], mu=z['mu'], sd=z['sd'], lam=float(z['lam']), alpha=float(z['alpha']),
                variant=str(z['variant']), sources=[str(s) for s in z['sources']], drop=[str(s) for s in z['drop']],
                names=[str(s) for s in z['names']], cols=z['cols'], files=json.loads(str(z['files'])),
                pidx=(z['pidx'] if 'pidx' in z.files and len(z['pidx']) else None))


def verify_files(m, split):
    """A13.2: refuse (raise) unless every source of the frozen model has a record for this split, its current files are
    exactly the frozen ones, every file exists and every SHA-256 matches the frozen manifest."""
    for s in m['sources']:
        per = m['files'].get(s, {})
        if split not in per:
            raise AssertionError('A13.2 refused: source %s has no %s record in the frozen manifest' % (s, split))
        rec = per[split]
        rec = [rec] if isinstance(rec[0], str) else rec      # models frozen before A3 store one [rel, sha]
        now = [os.path.relpath(f, ROOT) for f in source_files(s, split)]
        if sorted(now) != sorted(r[0] for r in rec):
            raise AssertionError('A13.2 refused: %s %s files %s differ from the frozen %s' % (s, split, now,
                                                                                         [r[0] for r in rec]))
        for rel, h in rec:
            f = os.path.join(ROOT, rel)
            if not os.path.exists(f):
                raise AssertionError('A13.2 refused: %s is missing (frozen sha %s)' % (rel, h[:12]))
            if sha256(f) != h:
                raise AssertionError('A13.2 refused: %s changed since the model was frozen (%s)' % (rel, h[:12]))


def write_candidate(model_path, tag, out_dir=None, qlogp_tag=None):
    m = load_model(model_path)
    verify_files(m, 'test')
    qinfo, gids, n = test_questions()
    X, names = features(m['sources'], 'test', gids, n)
    if m['variant'] == 'nofit_pool':
        lp, _ = nofit_logp(m['sources'], 'test', gids, n)
    else:
        assert [names[i] for i in m['cols']] == m['names']
        lp = apply(m, X[:, m['cols']], n.astype(float))
    pred = np.empty(len(qinfo), int)
    for sp in ('public', 'private'):
        idx = np.flatnonzero(qinfo.test_split.to_numpy() == sp)
        assert len(idx) == 400
        perm = np.random.default_rng([7, 0]).permutation(len(idx))
        pred[idx[perm]] = ek.decode_balanced(lp[idx[perm]], per_level=40)
        assert (np.bincount(pred[idx], minlength=K) == 40).all()
    sub = pd.read_csv(SAMPLE_SUB)
    out = pd.DataFrame({'question_id': qinfo.question_id, 'pred_rank': np.array(LEVELS)[pred]})
    assert len(out) == 800 and (out.question_id.to_numpy() == sub.question_id.to_numpy()).all()
    p = os.path.join(out_dir or TRIAL, 'candidate_%s.csv' % tag)
    out.to_csv(p, index=False, lineterminator='\n')
    np.savez(os.path.join(STACK, 'test_qlogp_%s.npz' % (qlogp_tag or tag)), qid=qinfo.question_id.to_numpy().astype(str), logp=lp)
    # shift diagnostic: test feature means vs dev (in dev SD units)
    qd = qset_from_draws(ek.make_draws('dev'), 'dev', m['sources'], 'dev')
    z = (X.mean(0) - qd['X'].mean(0)) / np.maximum(qd['X'].std(0), 1e-12)
    big = [(nm, round(float(v), 2)) for nm, v in zip(names, z) if abs(v) > 0.2]
    print('wrote %s (800 rows, sample order; 40 per level per split). Test-vs-dev feature shift |z|>0.2: %s' % (p, big))
    return p


def holdout_run(model_path, final=False, curve=True):
    """LEADER ONLY (protocol section 3): score the frozen pipeline once on holdout."""
    if not final:
        raise PermissionError('holdout is scored once, by the leader: pass --final')
    m = load_model(model_path)
    verify_files(m, 'holdout')
    d = ek.make_draws('holdout')
    qs = qset_from_draws(d, 'holdout', m['sources'], 'holdout')
    nf = m['variant'] == 'nofit_pool'

    def run(dd, qq):
        if nf:
            return nofit_logp(m['sources'], 'holdout', dd['gids'], dd['n'].ravel())[0]
        return apply(m, qq['X'][:, m['cols']], qq['n'])
    lp = run(d, qs)
    res = ek.evaluate_questions(lp.reshape(qs['R'], qs['Q'], K), 'holdout', d, final=True)
    print(ek.format_result(res, 'HOLDOUT ' + os.path.basename(model_path)))
    if curve:
        for nn in ek.CURVE_N:
            dc = ek.make_draws('holdout', fixed_n=nn)
            qc = qset_from_draws(dc, 'holdout', m['sources'], 'holdout')
            rc = ek.evaluate_questions(run(dc, qc).reshape(qc['R'], qc['Q'], K), 'holdout', dc, final=True)
            print('  n=%2d  %.4f +/- %.4f  /  %.4f' % (nn, rc['balanced']['mean'], rc['balanced']['se'],
                                                     rc['expscore']['mean']))
    return res


def _per_q(ql, draws, dec):
    """Per-question scores [R,Q] with evalkit's decoder and the same per-draw shuffle as evaluate_questions."""
    R, Q = draws['label'].shape
    pred = np.empty((R, Q), int)
    for r in range(R):
        perm = np.random.default_rng([7, r]).permutation(Q)
        pred[r, perm] = ek.DECODERS[dec](ql[r][perm])
    return ek.per_question_score(pred, draws['label'])


def paired(qa, qb, draws, B=300):
    """Mean difference a - b and its player-bootstrap SE (evalkit._boot_se on per-question differences)."""
    out = {}
    for dec in ('balanced', 'expscore'):
        d = _per_q(qa, draws, dec) - _per_q(qb, draws, dec)
        out[dec] = (float(d.mean()), ek._boot_se(draws, d, B))
    return out


def load_q(spec, draws):
    """'oof:<file in data/stack>' or 'nofit:<src,src>' -> [R,Q,10] question logp on the dev draws."""
    kind, _, arg = spec.partition(':')
    R, Q = draws['n'].shape
    if kind == 'oof':
        return np.load(os.path.join(STACK, arg))['oof']
    if kind == 'nofit':
        return nofit_logp(arg.split(','), 'dev', draws['gids'], draws['n'].ravel())[0].reshape(R, Q, K)
    raise ValueError(spec)


# ----------------------------------------------------------------------------- checks
def leakcheck():
    p = ek.players().set_index('player_id').split
    cp = pd.read_csv(CALIB_POOL, dtype={'player_id': str})
    cpl = pd.read_csv(handfeat.CALIB_PLAYERS, dtype={'player_id': str})
    print('calib pool sha256 %s (canonical: %s)' % (sha256(CALIB_POOL), sha256(CALIB_POOL) == CALIB_POOL_SHA))
    print('calib players %d, splits %s; pool players == calib_players.csv: %s' % (
        cp.player_id.nunique(), p.reindex(cp.player_id.unique()).value_counts().to_dict(),
        set(cp.player_id) == set(cpl.player_id)))
    ek.assert_no_leak(cp.player_id.unique(), 'dev')
    ek.assert_no_leak(cp.gid.to_numpy(np.int64), 'dev')
    print('evalkit.assert_no_leak(calib players / calib gids, dev and holdout): OK')
    g = ek.games_table().set_index('gid')
    cg = set(g.index[g.player_id.isin(set(cp.player_id))])
    lists = {'cnn pilot train_gids': 'data/preds/cnn_v2/pilot/train_gids.npy',
             'cnn full train_gids': 'data/preds/cnn_v2/run/train_gids.npy'}
    for nm, f in lists.items():
        fp = os.path.join(ROOT, f)
        if os.path.exists(fp):
            tg = np.load(fp)
            tp = set(g.loc[np.asarray(tg, np.int64), 'player_id'])
            print('%s: %d games, calib-player games inside: %d, calib players inside: %d, dev/holdout players: %d' % (
                nm, len(tg), len(cg & set(tg.tolist())), len(tp & set(cp.player_id)),
                sum(p.get(x) in ('dev', 'holdout') for x in tp)))
        else:
            print('%s: %s not present yet' % (nm, f))
    for f in ('data/preds/cnn_v2/pilot/ival_players.txt', 'data/preds/cnn_v2/run/ival_players.txt'):
        fp = os.path.join(ROOT, f)
        if os.path.exists(fp):
            iv = set(open(fp).read().split())
            print('%s: %d players, calib inside: %d, dev/holdout inside: %d' % (
                f, len(iv), len(iv & set(cp.player_id)), sum(p.get(x) in ('dev', 'holdout') for x in iv)))
    f = ek.player_folds('dev', 5, 0)
    print('dev folds: %d players, each in one fold: %s' % (len(f), f.player_id.is_unique))


def selftest():
    """Feature alignment with evalkit, fit sanity, and decoder/order checks on the cnn pilot."""
    d = ek.make_draws('dev')
    src = 'cnn_pilot'
    qs = qset_from_draws(d, 'dev', [src], 'dev')
    sg, a, _ = game_table(src, 'dev')
    ql = ek.aggregate_questions(sg, a.astype(np.float32), d, 'meanlogp').reshape(-1, K)
    lp = qs['X'][:, :K]
    ref = ql - ql.mean(1, keepdims=True)
    err = np.abs(lp - ref).max()
    print('  lp block == centred evalkit meanlogp aggregate: max abs err %.2e' % err)
    assert err < 1e-4
    # identity-ish: a stacker that only re-weights cnn logp must reproduce evalkit's direct score roughly
    R, Q = d['n'].shape
    res0 = ek.evaluate_questions(ql.reshape(R, Q, K), 'dev', d, boot=20)
    print('  direct evalkit cnn pilot balanced %.4f' % res0['balanced']['mean'])
    # fit sanity on synthetic data: recover a planted LR
    rng = np.random.default_rng(0)
    Xs = rng.normal(size=(4000, 5))
    Wt = rng.normal(size=(5, K))
    ys = np.array([rng.choice(K, p=np.exp(z - np.logaddexp.reduce(z))) for z in Xs @ Wt])
    for v in ('lr_plain', 'lr_tau', 'ord_tau'):
        th = fit(Xs, ys, np.full(4000, N_REF), v, 1e-4)
        lpv = predict(th, Xs, np.full(4000, N_REF), v)
        assert np.allclose(np.exp(lpv).sum(1), 1)
        print('  %s on planted LR data: train CE %.3f (uniform %.3f)' % (v, -lpv[np.arange(4000), ys].mean(), np.log(K)))
    # amendment S1 unit check (no fit): pool_tau with W=0, beta=1, alpha=0, b=0 == evalkit meanlogp aggregate
    pidx = pool_index(qs['names'])
    F = qs['X'].shape[1]
    th = np.zeros(n_params(F, 'pool_tau', len(pidx)))
    th[F * K + K + 1:] = 1.0
    lp0 = predict(th, np.zeros_like(qs['X']), qs['n'], 'pool_tau', _O(qs['X'], pidx))
    e0 = np.abs(lp0 - ql).max()
    print('  pool_tau zero-fit (W=0, beta=1, alpha=0) == evalkit meanlogp aggregate: max abs err %.2e' % e0)
    assert e0 < 1e-4
    for s, agg in (('cnn_pilot', 'meanlogp'), ('permove_pilot', 'sumlogp')):
        sg2, a2, _ = game_table(s, 'dev')
        ref2 = ek.aggregate_questions(sg2, a2.astype(np.float32), d, agg).reshape(-1, K)
        lp2, _ = nofit_logp([s], 'dev', d['gids'], d['n'].ravel())
        e2 = np.abs(lp2 - ref2).max()
        print('  no-fit pool [%s] == evalkit %s aggregate: max abs err %.2e' % (s, agg, e2))
        assert e2 < 1e-4
    print('SELFTEST PASSED')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['devcv', 'calib2dev', 'final', 'holdout', 'leakcheck', 'selftest', 'candidate',
                                    'nofit', 'paired', 'cachefeat'])
    ap.add_argument('--sets', default='dev', help='cachefeat: comma list of dev, n5, n10, n15, n20, calib, test')
    ap.add_argument('--member', action='append', default=[],
                    help="A3: add a member to a logp source, e.g. cnn=data/preds/cnn_v2b/cnn_v2b_{split}.npz")
    ap.add_argument('--workers', type=int, default=1, help='parallel outer-fold processes for devcv (same results)')
    ap.add_argument('--folds', default='', help='chunked devcv: comma list of outer folds to fit and store')
    ap.add_argument('--combine', action='store_true', help='chunked devcv: score the stored folds once')
    ap.add_argument('--out-tag', default='', help='devcv: write partial_/oof_<config>__<tag>.npz (never overwritten)')
    ap.add_argument('--a', default='')
    ap.add_argument('--b', default='')
    ap.add_argument('--sources', default='cnn_pilot,permove_pilot,hand')
    ap.add_argument('--variant', default='lr_tau', choices=['lr_tau', 'lr_plain', 'ord_tau', 'pool_tau', 'nofit_pool'])
    ap.add_argument('--drop', default='', help='comma list: a source name or a feature name like hand:hd1')
    ap.add_argument('--curve', action='store_true')
    ap.add_argument('--stage', default='P')
    ap.add_argument('--note', default='')
    ap.add_argument('--tag', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--final', action='store_true')
    a = ap.parse_args()
    for mspec in a.member:
        nm, _, tmpl = mspec.partition('=')
        assert SOURCES[nm]['kind'] == 'logp' and '{split}' in tmpl, mspec
        if tmpl not in SOURCES[nm]['members']:
            SOURCES[nm]['members'].append(tmpl)
        print('A3 members of %s: %s' % (nm, SOURCES[nm]['members']))
    global WORKERS, FOLDS, COMBINE, OUT_TAG
    WORKERS = a.workers
    FOLDS = [int(x) for x in a.folds.split(',') if x != ''] or None
    COMBINE = a.combine
    if a.out_tag and not all(c.isalnum() or c in '_.-' for c in a.out_tag):
        sys.exit('--out-tag: letters, digits, _ . - only (got %r)' % a.out_tag)
    OUT_TAG = a.out_tag
    src = [s for s in a.sources.split(',') if s]
    drop = [s for s in a.drop.split(',') if s] or None
    if a.cmd == 'devcv':
        devcv(src, a.variant, drop, a.curve, a.stage, note=a.note)
    elif a.cmd == 'calib2dev':
        calib2dev(src, a.variant, drop, a.stage, note=a.note)
    elif a.cmd == 'final':
        final(src, a.variant, a.tag or a.variant, drop)
    elif a.cmd == 'paired':
        d = ek.make_draws('dev')
        res = paired(load_q(a.a, d), load_q(a.b, d), d)
        print('paired %s  minus  %s: balanced %+.4f +/- %.4f | expscore %+.4f +/- %.4f' % (
            a.a, a.b, res['balanced'][0], res['balanced'][1], res['expscore'][0], res['expscore'][1]))
    elif a.cmd == 'cachefeat':   # build + cache question features only (no fit, no score)
        for setname in a.sets.split(','):
            t0 = time.time()
            if setname == 'test':
                qi, g, n = test_questions()
                X, nm = features(src, 'test', g, n)
            elif setname == 'calib':
                d = calib_draws()
                X, nm = features(src, 'calib', d['gids'], d['n'].ravel())
            else:
                d = ek.make_draws('dev') if setname == 'dev' else ek.make_draws('dev', fixed_n=int(setname[1:]))
                X, nm = features(src, 'dev', d['gids'], d['n'].ravel())
            print('cachefeat %s: %s, %d features, finite %s, %.0f s' % (setname, X.shape, len(nm), np.isfinite(X).all(),
                                                                       time.time() - t0), flush=True)
    elif a.cmd == 'nofit':
        nofit_eval(src, stage=a.stage, note=a.note)
    elif a.cmd == 'candidate':
        write_candidate(a.model, a.tag)
    elif a.cmd == 'holdout':
        if not a.final:
            sys.exit('REFUSED: holdout is scored once, by the leader (protocol section 3). Pass --final to do so.')
        holdout_run(a.model, final=True)
    elif a.cmd == 'leakcheck':
        leakcheck()
    else:
        selftest()


if __name__ == '__main__':
    main()
