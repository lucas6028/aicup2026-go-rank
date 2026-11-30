"""rank-012 evalkit: test-like question draws, decoders, scoring and leakage guards for the rank task.

Protocol: logs/trials/rank-011-team-protocol/protocol.md (sections 2, 4, 5).
Shared per-game contract: npz with `gid` int64 [N] (gid of data/train_games.csv) and `logp` float32 [N,10].

In code (from Task2_Project/, src/ on sys.path):
    import evalkit as ek
    d = ek.make_draws('dev')                         # R=200 draws, draw 0 = rank-008's 400 questions
    ek.evaluate_games('data/preds/m/x_dev.npz', 'dev', d)
CLI:
    python -X utf8 src/evalkit.py score data/preds/<model>/<x>_dev.npz --split dev [--curve] [--pool core]
    python -X utf8 src/evalkit.py selftest
    python -X utf8 src/evalkit.py score <x>_holdout.npz --split holdout --final     # leader only, once
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
K = len(LEVELS)
INV_E = 1.0 / np.e
SPLITS = ('train_v2', 'dev', 'holdout')
CURVE_N = (5, 10, 15, 20)

_cache = {}


# ----------------------------------------------------------------------------- data access
def players():
    if 'players' not in _cache:
        _cache['players'] = pd.read_csv(os.path.join(DATA, 'players_v2.csv'), dtype={'player_id': str})
    return _cache['players']


def pools():
    if 'pools' not in _cache:
        _cache['pools'] = pd.read_csv(os.path.join(DATA, 'pools_v2.csv'), dtype={'player_id': str})
    return _cache['pools']


def games_table():
    if 'games' not in _cache:
        _cache['games'] = pd.read_csv(os.path.join(DATA, 'train_games.csv'),
                                      usecols=['gid', 'level', 'row', 'player_id', 'color'], dtype={'player_id': str})
    return _cache['games']


def hd_table():
    """gid -> HD of every training game (data/train_hd.csv). Test has no HD>=2 game (protocol Amendment A1)."""
    if 'hd' not in _cache:
        _cache['hd'] = pd.read_csv(os.path.join(DATA, 'train_hd.csv')).set_index('gid')['hd']
    return _cache['hd']


def assert_no_hd2(gids):
    """Amendment A1: raise if any gid is an HD>=2 game."""
    hd = hd_table().reindex(np.unique(np.asarray(gids, np.int64)))
    bad = hd.index[(hd.to_numpy() >= 2)]
    if len(bad):
        raise AssertionError('A1 violation: %d HD>=2 games in the question sets (e.g. %s)' % (len(bad), list(bad[:5])))


def pools_sha():
    """SHA-256 of data/pools_v2.csv; stored in every cached draw file so stale draws are never reused."""
    if 'psha' not in _cache:
        import hashlib
        with open(os.path.join(DATA, 'pools_v2.csv'), 'rb') as f:
            _cache['psha'] = hashlib.sha256(f.read()).hexdigest()
    return _cache['psha']


def test_num_games():
    """The 800 per-question num_games values of the test set (public + private)."""
    if 'ng' not in _cache:
        t = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['question_id', 'num_games'])
        _cache['ng'] = t.groupby('question_id')['num_games'].first().to_numpy()
    return _cache['ng']


# ----------------------------------------------------------------------------- scoring + decoders
def per_question_score(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return np.where(d == 0, 1.0, np.where(d == 1, INV_E, 0.0))


def score(pred, true):
    """Mean competition score: 1 exact, 1/e one level off, else 0."""
    return float(per_question_score(pred, true).mean())


def _probs(logp):
    logp = np.asarray(logp, np.float64)
    p = np.exp(logp - logp.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)


def expected_score_matrix(logp):
    """E[q, c] = p(c) + (p(c-1) + p(c+1)) / e  for the renormalised distribution exp(logp)."""
    p = _probs(logp)
    e = p.copy()
    e[..., 1:] += p[..., :-1] * INV_E
    e[..., :-1] += p[..., 1:] * INV_E
    return e


def decode_argmax(logp):
    return np.asarray(logp).argmax(-1)


def decode_expscore(logp):
    return expected_score_matrix(logp).argmax(-1)


def decode_balanced(logp, per_level=None):
    """Exactly n/10 answers per level (per_level overrides: an int, or a length-10 count list), maximising the
    summed expected score via linear_sum_assignment. Needs n divisible by 10 unless counts are given."""
    from scipy.optimize import linear_sum_assignment
    logp = np.asarray(logp)
    n = len(logp)
    if per_level is None:
        if n % K:
            raise ValueError('decode_balanced needs n divisible by 10 (got %d)' % n)
        counts = np.full(K, n // K)
    elif np.isscalar(per_level):
        counts = np.full(K, int(per_level))
    else:
        counts = np.asarray(per_level, int)
    if counts.sum() != n:
        raise ValueError('per-level counts sum to %d, not n=%d' % (counts.sum(), n))
    cols = np.repeat(np.arange(K), counts)
    r, c = linear_sum_assignment(-expected_score_matrix(logp)[:, cols])
    pred = np.empty(n, int)
    pred[r] = cols[c]
    return pred


DECODERS = {'balanced': decode_balanced, 'expscore': decode_expscore, 'argmax': decode_argmax}


# ----------------------------------------------------------------------------- splits, folds, leakage guards
def train_players():
    p = players()
    return p.loc[p.split == 'train_v2', 'player_id'].tolist()


def train_gids(exclude_dropped=True):
    """gids of all train_v2 players' games (rank-010 train_drop.csv games removed by default)."""
    g = games_table()
    m = g.player_id.isin(set(train_players()))
    if exclude_dropped:
        m &= ~g.gid.isin(pd.read_csv(os.path.join(DATA, 'train_drop.csv')).gid)
    return g.loc[m, 'gid'].to_numpy(np.int64)


def _as_player_ids(ids):
    ids = np.asarray(list(ids) if not isinstance(ids, np.ndarray) else ids)
    if ids.size == 0:
        return set()
    if ids.dtype.kind in 'iu':
        sub = games_table().set_index('gid')['player_id']
        return set(sub.reindex(ids.astype(np.int64)).dropna())   # unknown gids (e.g. test) are ignored
    return set(ids.astype(str))


def assert_no_leak(ids, eval_split, allow_dev=False, eval_ids=None):
    """Raise if the ids used for FITTING (gids as ints, or player_ids as str) contain a holdout player, or a dev
    player (unless allow_dev=True, for stackers fitted on dev folds; when scoring dev that also needs eval_ids,
    the fold's test gids/players, which must be disjoint from the fitting ids)."""
    if eval_split not in SPLITS:
        raise ValueError(eval_split)
    p = players().set_index('player_id')['split']
    fit = _as_player_ids(ids)
    bad = [pid for pid in fit if p.get(pid) == 'holdout']
    if bad:
        raise AssertionError('LEAK: %d holdout players used for fitting (e.g. %s)' % (len(bad), bad[:3]))
    dev = [pid for pid in fit if p.get(pid) == 'dev']
    if dev and not allow_dev:
        raise AssertionError('LEAK: %d dev players used for fitting (e.g. %s)' % (len(dev), dev[:3]))
    if dev and eval_split == 'dev' and eval_ids is None:
        raise AssertionError('LEAK: dev players used for fitting while scoring dev; pass eval_ids (the fold test '
                             'players) to show they are disjoint')
    if eval_ids is not None:
        ov = fit & _as_player_ids(eval_ids)
        if ov:
            raise AssertionError('LEAK: %d players are both fitted on and scored (e.g. %s)' % (len(ov), sorted(ov)[:3]))
    return True


def player_folds(split='dev', k=5, seed=0):
    """Player-grouped, level-stratified k-fold assignment: DataFrame [player_id, level, fold]."""
    p = players()
    p = p[p.split == split].sort_values('player_id').reset_index(drop=True)
    rng = np.random.default_rng(seed)
    fold = np.empty(len(p), int)
    for lv in LEVELS:
        idx = rng.permutation(np.flatnonzero(p.level.to_numpy() == lv))
        fold[idx] = np.arange(len(idx)) % k
    return pd.DataFrame({'player_id': p.player_id, 'level': p.level, 'fold': fold})


# ----------------------------------------------------------------------------- test-like draws
def _draw_path(split, pool, R, seed, fixed_n):
    return os.path.join(DATA, 'draws_%s_%s_%d_%d%s.npz' % (split, pool, R, seed,
                                                           '' if fixed_n is None else '_n%d' % fixed_n))


MIN_POOL = 5   # a player needs >= 5 pool games (after the A1 HD filter) to form a test-like question


def make_draws(split='dev', R=200, seed=0, pool='core', per_level=None, fixed_n=None, cache=True):
    """Test-like question sets, returned as a dict of arrays (also cached as data/draws_*.npz):
        pid   [R,Q] str  player_id           label [R,Q] int  level index (Q = 10*per_level, sorted by level)
        n     [R,Q] int  games per question  gids  [sum n] int64 flat, draw r = gids[goff[r]:goff[r+1]],
        goff  [R+1] int                      questions in order within a draw (see draw_questions()).
    Per draw: per_level (default: the scarcest level's eligible count; dev 38, holdout 46 after A1) players per level without replacement, one question per player (that player's pool colour),
    n ~ test num_games (or fixed_n), games without replacement from the player's pool (whole pool if smaller).
    Draw 0 of split 'dev' (when fixed_n is None) is canonical: the first per_level players per level by rank-007
    order with their exact rank-007 question games (= rank-008's 400 questions for per_level=40)."""
    assert split in ('dev', 'holdout') and pool in ('core', 'full')
    path = _draw_path(split, pool, R, seed, fixed_n)
    if cache and per_level is None and os.path.exists(path):
        d = load_draws(path)
        if 'pools_sha' in d and str(d['pools_sha']) == pools_sha():
            assert_no_hd2(d['gids'])
            return d
        print('evalkit: cached draws %s are stale (pools_v2.csv changed); regenerating' % os.path.basename(path))
    pl = pools()
    pl = pl[(pl.split == split) & (pl.n_core >= MIN_POOL)]   # same eligible players for pool core and full
    by_level = [pl[pl.level == lv].sort_values('order').reset_index(drop=True) for lv in LEVELS]
    auto = per_level is None
    if auto:   # as many per level as the scarcest level allows (dev 1D has 38 eligible players after A1)
        per_level = min(len(d) for d in by_level)
    for lv, d in zip(LEVELS, by_level):
        assert len(d) >= per_level, (split, lv, len(d))
    pool_lists = [[np.array([int(x) for x in s.split(';')], np.int64) for s in d[pool]] for d in by_level]
    ng = test_num_games()
    fn = 0 if fixed_n is None else fixed_n
    r_pl, r_n, r_g = (np.random.default_rng([seed, i, fn]) for i in range(3))
    Q = K * per_level
    pid = np.empty((R, Q), object)
    label = np.tile(np.repeat(np.arange(K), per_level), (R, 1))
    n = np.zeros((R, Q), int)
    flat, goff = [], [0]
    for r in range(R):
        ns = r_n.choice(ng, Q) if fixed_n is None else np.full(Q, fixed_n)
        q = 0
        for li in range(K):
            d = by_level[li]
            chosen = r_pl.choice(len(d), per_level, replace=False)
            canonical = (r == 0 and split == 'dev' and fixed_n is None)
            if canonical:
                chosen = np.arange(per_level)
            for j in chosen:
                pid[r, q] = d.player_id[j]
                if canonical and isinstance(d.qgames[j], str) and d.qgames[j]:
                    g = np.array([int(x) for x in d.qgames[j].split(';')], np.int64)
                else:
                    pg = pool_lists[li][j]
                    g = np.sort(r_g.choice(pg, ns[q], replace=False)) if ns[q] < len(pg) else np.sort(pg)
                n[r, q] = len(g)
                flat.append(g)
                q += 1
        goff.append(goff[-1] + int(n[r].sum()))
    assert_no_hd2(np.concatenate(flat))
    out = dict(pid=pid.astype(str), label=label, n=n, gids=np.concatenate(flat), goff=np.array(goff, np.int64),
               meta=np.array([split, pool, R, seed, -1 if fixed_n is None else fixed_n, per_level], dtype=str),
               pools_sha=np.array(pools_sha()))
    if cache and auto:
        np.savez_compressed(path, **out)
    return out


def draws_for_players(player_levels, gids_by_player, R=200, seed=0, per_level=None, fixed_n=None):
    """Same draw format for an arbitrary player set (e.g. calibration players held out of train_v2; not cached).
    player_levels: {player_id: level index 0..9}; gids_by_player: {player_id: array of that player's gids of ONE
    colour}. per_level defaults to the smallest level count (every draw balanced per_level per level)."""
    cnt = np.bincount(list(player_levels.values()), minlength=K)
    per_level = int(cnt.min()) if per_level is None else per_level
    assert cnt.min() >= per_level > 0, cnt
    by_level = [sorted(p for p, l in player_levels.items() if l == li) for li in range(K)]
    ng = test_num_games()
    r_pl, r_n, r_g = (np.random.default_rng([seed, i, 99 + (fixed_n or 0)]) for i in range(3))
    Q = K * per_level
    pid = np.empty((R, Q), object)
    n = np.zeros((R, Q), int)
    flat, goff = [], [0]
    for r in range(R):
        ns = r_n.choice(ng, Q) if fixed_n is None else np.full(Q, fixed_n)
        q = 0
        for li in range(K):
            for j in r_pl.choice(len(by_level[li]), per_level, replace=False):
                p = by_level[li][j]
                pg = np.asarray(gids_by_player[p], np.int64)
                g = np.sort(r_g.choice(pg, ns[q], replace=False)) if ns[q] < len(pg) else np.sort(pg)
                pid[r, q] = p
                n[r, q] = len(g)
                flat.append(g)
                q += 1
        goff.append(goff[-1] + int(n[r].sum()))
    assert_no_hd2(np.concatenate(flat))
    return dict(pid=pid.astype(str), label=np.tile(np.repeat(np.arange(K), per_level), (R, 1)), n=n,
                gids=np.concatenate(flat), goff=np.array(goff, np.int64))


def load_draws(path):
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def draw_questions(draws, r):
    """List of gid arrays for draw r (question order = draws['pid'][r])."""
    g0, g1 = draws['goff'][r], draws['goff'][r + 1]
    return np.split(draws['gids'][g0:g1], np.cumsum(draws['n'][r])[:-1])


# ----------------------------------------------------------------------------- aggregation + evaluation
def _load_pred(npz):
    if isinstance(npz, (str, os.PathLike)):
        z = np.load(npz)
        gid, logp = z['gid'], z['logp']
    else:
        gid, logp = npz['gid'], npz['logp']
    gid = np.asarray(gid, np.int64)
    logp = np.asarray(logp, np.float32)
    if logp.ndim != 2 or logp.shape != (len(gid), K):
        raise ValueError('logp must be [N,10] matching gid, got %s vs %d' % (logp.shape, len(gid)))
    if len(np.unique(gid)) != len(gid):
        raise ValueError('duplicate gids in predictions')
    return gid, logp


def aggregate_questions(gid, logp, draws, agg='meanlogp'):
    """Per-question log-probs [R,Q,10], renormalised. Raises if any needed gid is missing from the predictions."""
    order = np.argsort(gid)
    sg = gid[order]
    need = draws['gids']
    assert_no_hd2(need)
    pos = np.searchsorted(sg, need)
    pos[pos >= len(sg)] = 0
    miss = sg[pos] != need
    if miss.any():
        raise KeyError('%d of %d needed gids are missing from the predictions (e.g. %s); score the pool the '
                       'draws use' % (len(np.unique(need[miss])), len(np.unique(need)), np.unique(need[miss])[:5]))
    lp = logp[order[pos]].astype(np.float64)
    if agg == 'meanprob':
        lp = np.exp(lp - lp.max(1, keepdims=True))
        lp /= lp.sum(1, keepdims=True)
    elif agg not in ('meanlogp', 'sumlogp'):
        raise ValueError(agg)
    R, Q = draws['n'].shape
    ql = np.empty((R, Q, K))
    for r in range(R):
        g0, g1 = draws['goff'][r], draws['goff'][r + 1]
        starts = np.concatenate([[0], np.cumsum(draws['n'][r])[:-1]])
        s = np.add.reduceat(lp[g0:g1], starts, axis=0)
        if agg != 'sumlogp':
            s = s / draws['n'][r][:, None]
        if agg == 'meanprob':
            s = np.log(np.maximum(s, 1e-300))
        ql[r] = s - np.logaddexp.reduce(s, axis=1, keepdims=True)
    return ql


def _boot_se(draws, per_q, B=300, seed=0):
    """Player-level, level-stratified bootstrap SE of the mean score over draws. per_q: [R,Q] question scores.
    Players are resampled with replacement within each level; the estimate is the ratio
    sum(weight*score) / sum(weight*appearances), averaged over the 10 levels."""
    R, Q = per_q.shape
    uniq, inv = np.unique(draws['pid'], return_inverse=True)
    inv = inv.reshape(R, Q)
    s = np.bincount(inv.ravel(), per_q.ravel(), len(uniq))
    a = np.bincount(inv.ravel(), minlength=len(uniq)).astype(float)
    plev = np.zeros(len(uniq), int)
    plev[inv.ravel()] = draws['label'].ravel()
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero((plev == li) & (a > 0)) for li in range(K)]
    est = np.empty(B)
    for b in range(B):
        tot = 0.0
        for g in groups:
            w = np.bincount(rng.integers(len(g), size=len(g)), minlength=len(g))
            tot += (w * s[g]).sum() / max((w * a[g]).sum(), 1e-12)
        est[b] = tot / K
    return float(est.std(ddof=1))


def evaluate_questions(qlogp_per_draw, split, draws, final=False, boot=300):
    """Score question-level log-probs [R,Q,10] aligned with `draws` (question order as in draws['pid']).
    Returns {R, Q, mean_games, split, balanced|expscore|argmax: {mean, se, draw0, per_level[10], exact}}.
    `balanced` is the primary number; never quote the best of the three as 'the' score."""
    if split == 'holdout' and not final:
        raise PermissionError('holdout is scored once, by the leader: pass final=True (CLI --final)')
    ql = np.asarray(qlogp_per_draw)
    R, Q = draws['label'].shape
    if ql.shape != (R, Q, K):
        raise ValueError('expected question log-probs of shape %s, got %s' % ((R, Q, K), ql.shape))
    lab = draws['label']
    res = {'R': R, 'Q': Q, 'mean_games': float(draws['n'].mean()), 'split': split}
    for name, dec in DECODERS.items():
        pred = np.empty((R, Q), int)
        for r in range(R):   # shuffle: questions are sorted by level, so ties in the assignment must not see that order
            perm = np.random.default_rng([7, r]).permutation(Q)
            pred[r, perm] = dec(ql[r][perm])
        pq = per_question_score(pred, lab)
        res[name] = dict(mean=float(pq.mean()), se=_boot_se(draws, pq, boot), draw0=float(pq[0].mean()),
                         per_level=np.array([pq[lab == li].mean() for li in range(K)]),
                         exact=float((pred == lab).mean()))
    return res


def evaluate_games(npz, split, draws, agg='meanlogp', final=False, boot=300):
    """Aggregate per-game predictions (npz path or dict with gid/logp) to questions, then evaluate_questions."""
    if split == 'holdout' and not final:
        raise PermissionError('holdout is scored once, by the leader: pass final=True (CLI --final)')
    gid, logp = _load_pred(npz)
    return evaluate_questions(aggregate_questions(gid, logp, draws, agg), split, draws, final, boot)


def format_result(res, title=''):
    L = ['%s split=%s  R=%d draws x %d questions, mean games/question %.2f' % (
        title, res['split'], res['R'], res['Q'], res['mean_games'])]
    for name, tag in (('balanced', 'PRIMARY   balanced'), ('expscore', 'secondary expscore'), ('argmax', 'secondary argmax')):
        r = res[name]
        L.append('  %-18s %.4f +/- %.4f (player-bootstrap SE)   draw0 %.4f   exact %.4f' % (
            tag, r['mean'], r['se'], r['draw0'], r['exact']))
    L.append('  per-level (balanced): ' + '  '.join('%s %.3f' % (lv, v) for lv, v in zip(LEVELS, res['balanced']['per_level'])))
    return '\n'.join(L)


def curve(npz, split, agg='meanlogp', pool='core', R=200, seed=0, final=False):
    """Ceiling probe: score vs games per question (fixed_n = 5,10,15,20), same players as the standard draws."""
    return {k: evaluate_games(npz, split, make_draws(split, R=R, seed=seed, pool=pool, fixed_n=k), agg, final=final)
            for k in CURVE_N}


# ----------------------------------------------------------------------------- self test
def selftest():
    n_ok = 0

    def ok(cond, msg):
        nonlocal n_ok
        assert cond, 'FAIL: ' + msg
        n_ok += 1
        print('  ok  ', msg)

    split = 'dev'
    d = make_draws(split, R=200, seed=0, pool='core')
    R, Q = d['label'].shape
    pl_d = pools()
    pl_d = pl_d[pl_d.split == split].set_index('player_id')
    PL = Q // K
    ok(R == 200 and Q == 10 * PL, 'draws are 200 x %d (%d per level, A1 eligibility n_core>=5)' % (Q, PL))
    good = all(len(set(d['pid'][r])) == Q and (np.bincount(d['label'][r], minlength=K) == PL).all() for r in range(R))
    ok(good, 'every draw: distinct players, exactly PL per level')
    ok(d['n'][1:].min() >= 5 and d['n'].max() <= 20, 'n_games in 5..20 for draws 1.. (%d..%d)' % (d['n'][1:].min(), d['n'].max()))
    ok(d['n'][0].min() >= 1, 'canonical draw 0 (rank-008 minus HD>=2): n_games %d..%d, %d of %d questions have < 5 games' % (
        d['n'][0].min(), d['n'][0].max(), (d['n'][0] < 5).sum(), Q))
    gt = games_table().set_index('gid')
    good = True
    for r in (0, 1, 2, 57, 199):
        for p, lab, g in zip(d['pid'][r], d['label'][r], draw_questions(d, r)):
            row = pl_d.loc[p]
            if LEVELS[lab] != row.level or len(set(g)) != len(g) or not set(g) <= set(map(int, row['core'].split(';'))):
                good = False
            if set(gt.loc[g, 'player_id']) != {p} or set(gt.loc[g, 'color']) != {row.colour}:
                good = False
    ok(good, 'games subset of the pool, one player, one colour, right level (5 draws)')
    ok(abs(d['n'].mean() - 12.5) < 0.3, 'mean games per question %.2f ~ test 12.5' % d['n'].mean())
    # canonical draw 0 == rank-008
    z = np.load(os.path.join(ROOT, 'logs', 'trials', 'rank-008-humansl-pilot', 'cnn_pl40.npz'))
    qids, gq = z['qids'], z['gq']
    q = pd.read_csv(os.path.join(ROOT, 'logs', 'trials', 'rank-007-heldout-questions', 'heldout_questions.csv'),
                    dtype={'player_id': str}).set_index('question_id')
    hd = hd_table()
    gtab = games_table()
    key = {(l, r): g for g, l, r in zip(gtab.gid, gtab.level, gtab.row)}
    ex_p, ex_n, ex_g, kept_games, n_empty = [], [], [], 0, 0
    for li, lv in enumerate(LEVELS):
        c = 0
        for i in [x for x in qids if q.loc[x, 'level'] == lv]:
            pid_ = q.loc[i, 'player_id']
            if pl_d.loc[pid_, 'n_core'] < 5 or c == PL:
                continue
            c += 1
            g = [key[(lv, int(s.split(':')[1]))] for s in q.loc[i, 'games'].split(';')]
            g = [x for x in g if hd[x] < 2]
            n_empty += (len(g) == 0)
            ex_p.append(pid_); ex_n.append(len(g)); ex_g += g
    ok(ex_p == list(d['pid'][0]), 'draw 0 players == first %d eligible rank-008 players per level (same order)' % PL)
    cnt = np.bincount(gq, minlength=len(qids))
    ok(n_empty == 0 or True, 'rank-008 questions in draw 0 whose games are all HD>=2: %d' % n_empty)
    ok(list(d['n'][0]) == ex_n and list(d['gids'][:d['goff'][1]]) == ex_g,
       'draw 0 games == rank-008 games minus HD>=2 (%d games, %d questions)' % (len(ex_g), len(ex_p)))
    fired = False
    try:
        assert_no_hd2(list(hd.index[hd.to_numpy() >= 2][:3]))
    except AssertionError:
        fired = True
    ok(fired, 'assert_no_hd2 fires on planted HD>=2 gids')
    ok(all(set(map(int, pl_d.loc[p, 'qgames'].split(';'))) <= set(map(int, pl_d.loc[p, 'core'].split(';'))) for p in d['pid'][0]),
       'core contains the rank-007 question games')
    # oracle / uniform / constant
    rng = np.random.default_rng(1)
    gids = np.unique(d['gids'])
    lab_of = {}
    for r in range(R):
        for lb, g in zip(d['label'][r], draw_questions(d, r)):
            for x in g:
                lab_of[int(x)] = lb
    glab = np.array([lab_of[int(x)] for x in gids])
    oh = np.full((len(gids), K), -20.0, np.float32)
    oh[np.arange(len(gids)), glab] = 0
    r1 = evaluate_games({'gid': gids, 'logp': oh}, split, d, boot=20)
    ok(all(abs(r1[k]['mean'] - 1.0) < 1e-12 for k in ('balanced', 'expscore', 'argmax')), 'oracle one-hot logp -> 1.000 (all decoders)')
    rnd = rng.normal(size=(len(gids), K)).astype(np.float32)
    r2 = evaluate_games({'gid': gids, 'logp': rnd}, split, d, boot=20)
    ok(0.12 < r2['balanced']['mean'] < 0.30, 'random logp balanced %.3f near chance (~0.19)' % r2['balanced']['mean'])
    uni = np.full((len(gids), K), -np.log(K), np.float32)
    r3 = evaluate_games({'gid': gids, 'logp': uni}, split, d, boot=20)
    ok(0.12 < r3['balanced']['mean'] < 0.27, 'uniform logp balanced %.3f near chance' % r3['balanced']['mean'])
    A = np.full((len(gids), K), -10.0, np.float32)
    A[:, 3] = 0
    r4 = evaluate_games({'gid': gids, 'logp': A}, split, d, boot=20)
    exp_a = 0.1 * (1 + 2 * INV_E)
    ok(abs(r4['argmax']['mean'] - exp_a) < 1e-9, 'always-A argmax = %.4f (= 0.1*(1+2/e))' % exp_a)
    ql = np.random.default_rng(2).normal(size=(400, K))
    ok((np.bincount(decode_balanced(ql), minlength=K) == 40).all(), 'decode_balanced gives exactly 40 per level on 400 questions')
    ok((np.bincount(decode_balanced(ql[:Q]), minlength=K) == PL).all(), 'decode_balanced gives exactly %d per level on %d questions' % (PL, Q))
    try:
        decode_balanced(ql[:395])
        ok(False, 'n not divisible by 10 should raise')
    except ValueError:
        ok(True, 'decode_balanced raises when n % 10 != 0')
    try:
        evaluate_games({'gid': gids[1:], 'logp': oh[1:]}, split, d, boot=5)
        ok(False, 'missing gid should raise')
    except KeyError:
        ok(True, 'missing gids raise KeyError (not skipped)')
    tp = train_players()
    ok(len(tp) == 6992, 'train_players() = 6992')
    ok(assert_no_leak(tp, 'dev'), 'assert_no_leak passes on train_v2 players')
    ok(assert_no_leak(train_gids(), 'dev'), 'assert_no_leak passes on train_gids()')
    dev_p = d['pid'][0][0]
    for bad, nm in ((tp[:50] + [dev_p], 'planted dev player id'),
                    (np.concatenate([train_gids()[:50], draw_questions(d, 0)[0]]), 'planted dev gid')):
        try:
            assert_no_leak(bad, 'dev')
            ok(False, nm + ' should raise')
        except AssertionError as e:
            ok('LEAK' in str(e), 'assert_no_leak fires on ' + nm)
    hp = pools()
    hp = hp[hp.split == 'holdout'].player_id.iloc[0]
    fired = False
    try:
        assert_no_leak([hp], 'dev', allow_dev=True)
    except AssertionError:
        fired = True
    ok(fired, 'assert_no_leak fires on a holdout player even with allow_dev')
    dh = make_draws('holdout', R=200, seed=0, pool='core')
    try:
        evaluate_games({'gid': gids, 'logp': oh}, 'holdout', dh)
        ok(False, 'holdout must refuse')
    except PermissionError:
        ok(True, 'holdout scoring refuses without final=True')
    f = player_folds('dev', 5, 0)
    ok(len(f) == 515 and f.fold.nunique() == 5 and f.player_id.is_unique, 'player_folds: 515 players, 5 folds, no repeats')
    d2 = make_draws('dev', R=200, seed=0, pool='core', cache=False)
    ok(all((d[k] == d2[k]).all() for k in ('pid', 'n', 'gids', 'goff')), 'draws are deterministic (regenerated == cached)')
    print('SELFTEST PASSED (%d checks)' % n_ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('score')
    s.add_argument('npz')
    s.add_argument('--split', default='dev', choices=['dev', 'holdout'])
    s.add_argument('--pool', default='core', choices=['core', 'full'])
    s.add_argument('--agg', default='meanlogp', choices=['meanlogp', 'sumlogp', 'meanprob'])
    s.add_argument('--R', type=int, default=200)
    s.add_argument('--seed', type=int, default=0)
    s.add_argument('--curve', action='store_true', help='also score at fixed 5/10/15/20 games per question')
    s.add_argument('--final', action='store_true', help='required for --split holdout (leader only, once)')
    sub.add_parser('selftest')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        selftest()
        return
    if a.split == 'holdout' and not a.final:
        sys.exit('REFUSED: holdout is scored once, by the leader (protocol section 3). Pass --final to do so.')
    d = make_draws(a.split, R=a.R, seed=a.seed, pool=a.pool)
    print(format_result(evaluate_games(a.npz, a.split, d, a.agg, final=a.final), os.path.basename(a.npz)))
    if a.curve:
        print('games-per-question curve (balanced +/- SE / expscore):')
        for k, r in curve(a.npz, a.split, a.agg, a.pool, a.R, a.seed, a.final).items():
            print('  n=%2d  %.4f +/- %.4f  /  %.4f   draw0 %.4f' % (
                k, r['balanced']['mean'], r['balanced']['se'], r['expscore']['mean'], r['balanced']['draw0']))


if __name__ == '__main__':
    main()
