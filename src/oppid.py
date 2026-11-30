"""rank-020: opponent identity. Style matching of one side of one game against player profiles.

Finding (logs/trials/rank-020-opponent-identity/notes.md): about 80% of the anonymous opponents in the
training games are themselves labelled training players. So
  A. the opponent of a question game can often be recognised as a labelled player, and
  B. the question's player often appears as the anonymous opponent in labelled players' games.
Either way a known label one pairing step away from the target becomes available.

This module is the matcher only (no labels): opening tokens of one side of one game, Dirichlet-smoothed
Naive Bayes log-likelihood ratio against a profile (a bag of sides attributed to one player).

Token families, for the side's own moves j = 0..K-1 (all games have >= 100 moves, so they always exist):
  op    (j, point)                 where the j-th own move is played
  ou    (point)                    the same without the move number
  bg    (point_j, point_j+1)       two consecutive own moves
  resp  (opponent's previous point, own point)
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
NP = 361
FAMILIES = ('op', 'ou', 'bg', 'resp')


class Tokens:
    """Token ids for both sides of every game of one moves array."""

    def __init__(self, moves, starts, K=20):
        self.K = K
        idx = np.asarray(starts, np.int64)[:, None] + np.arange(2 * K + 2)[None, :]
        self.first = np.asarray(moves)[idx].astype(np.int32)          # [N, 2K+2] plies
        assert self.first.max() < NP, 'pass in the opening'
        self.sizes = {'op': K * NP, 'ou': NP, 'bg': NP * NP, 'resp': (NP + 1) * NP}
        self.offsets, o = {}, 0
        for f in FAMILIES:
            self.offsets[f] = o
            o += self.sizes[f]
        self.V = o
        self.T = 4 * K                                                 # tokens per side
        self.fam_of_col = np.repeat(np.arange(4), K)                   # family of each token column

    def side(self, rows, black):
        """int64 [len(rows), 4K] token ids of the black (or white) side of games `rows`."""
        K = self.K
        f = self.first[rows]
        par = 0 if black else 1
        own = f[:, par::2][:, :K + 1]                                  # own moves 0..K
        if black:
            prev = np.concatenate([np.full((len(f), 1), NP, np.int32), f[:, 1::2][:, :K - 1]], 1)
        else:
            prev = f[:, 0::2][:, :K]
        j = np.arange(K)[None, :]
        o = self.offsets
        return np.concatenate([o['op'] + j * NP + own[:, :K],
                               o['ou'] + own[:, :K],
                               o['bg'] + own[:, :K] * NP + own[:, 1:K + 1],
                               o['resp'] + prev * NP + own[:, :K]], 1).astype(np.int64)


def count_matrix(tok, groups, n_groups, V):
    """Sparse [n_groups, V] token counts; `tok` [M, T] token ids, `groups` [M] profile index of each side."""
    M, T = tok.shape
    r = np.repeat(np.asarray(groups, np.int64), T)
    return sp.csr_matrix((np.ones(M * T, np.float32), (r, tok.ravel())), shape=(n_groups, V))


class Matcher:
    """Dirichlet-smoothed NB: score(side, profile) = sum_tok log(p(tok | profile) / p_bg(tok)).

    p(tok | profile) = (count + mu * p_bg(tok)) / (n_fam + mu), so
    score = sum_{tok with count > 0} log1p(count / (mu * p_bg(tok)))  -  sum_fam K * log1p(n_fam / mu)
    and n_fam = K * (number of sides in the profile) for every family.
    """

    def __init__(self, tokens, counts, n_sides, bg_counts, mu=3.0, weights=None):
        K, V = tokens.K, tokens.V
        self.tokens = tokens
        w = np.ones(4, np.float32) if weights is None else np.asarray(weights, np.float32)
        colfam = np.zeros(V, np.int8)
        for i, f in enumerate(FAMILIES):
            colfam[tokens.offsets[f]:tokens.offsets[f] + tokens.sizes[f]] = i
        # background probability per token, per family (add-0.5 smoothing inside each family)
        pbg = np.zeros(V, np.float64)
        for i, f in enumerate(FAMILIES):
            s = slice(tokens.offsets[f], tokens.offsets[f] + tokens.sizes[f])
            c = bg_counts[s].astype(np.float64) + 0.5
            pbg[s] = c / c.sum()
        self.pbg = pbg
        L = counts.tocsr().astype(np.float32).copy()
        L.data = (np.log1p(L.data / (mu * pbg[L.indices])) * w[colfam[L.indices]]).astype(np.float32)
        self.LT = L.T.tocsr()                                          # [V, n_profiles]
        n_sides = np.asarray(n_sides, np.float64)
        self.norm = (w.sum() * K * np.log1p(K * n_sides / mu)).astype(np.float32)
        self.n_profiles = counts.shape[0]
        self.T = tokens.T

    def scores(self, tok):
        """Dense [len(tok), n_profiles] float32 scores for query token rows."""
        M = len(tok)
        Q = sp.csr_matrix((np.ones(M * self.T, np.float32), (np.repeat(np.arange(M), self.T), tok.ravel())),
                          shape=(M, self.LT.shape[0]))
        return np.asarray((Q @ self.LT).todense()) - self.norm[None, :]


# ----------------------------------------------------------------------------- v2: conditional contexts
CFAMS = ('op', 'resp', 'bg', 'tri', 'seq')
_HP = np.uint64(1099511628211)


class CondTokens:
    """Tokens of ONE colour's side of every game, as (context, context+move) pairs per family.

    For the side's own move number j (0..K-1), played at ply i:
      op    context = j                                   move number
      resp  context = opponent's previous point
      bg    context = own previous point
      tri   context = (opponent's previous point, own previous point)
      seq   context = the exact sequence of all plies before i
    A profile that has never been in a context gives no evidence for that move (ratio 1), so late opening
    moves do not add noise the way the unconditional tokens of v1 did.
    `firsts` is a list of [N_k, >= 2K+2] ply arrays (e.g. train, test); sides are numbered in that order.
    """

    def __init__(self, firsts, black, K=16):
        self.K, self.black = K, black
        f = np.concatenate([np.asarray(a[:, :2 * K + 2], np.int64) for a in firsts], 0)
        N = len(f)
        self.N = N
        par = 0 if black else 1
        ii = par + 2 * np.arange(K)                                    # plies of the own moves
        m = f[:, ii]
        none = np.full((N, 1), NP, np.int64)
        opp_prev = f[:, ii - 1] if not black else np.concatenate([none, f[:, ii[1:] - 1]], 1)
        own_prev = np.concatenate([none, f[:, ii[:-1]]], 1)
        H = np.zeros((N, 2 * K + 2), np.uint64)                        # H[:, i] = hash of plies[0:i]
        h = np.full(N, 1469598103934665603, np.uint64)
        with np.errstate(over='ignore'):
            for i in range(2 * K + 1):
                H[:, i] = h
                h = (h * _HP) ^ (f[:, i].astype(np.uint64) + np.uint64(1))
            H[:, 2 * K + 1] = h
        j = np.broadcast_to(np.arange(K)[None, :], (N, K))
        keys = {'op': (j, j * NP + m),
                'resp': (opp_prev, opp_prev * NP + m),
                'bg': (own_prev, own_prev * NP + m),
                'tri': (opp_prev * (NP + 1) + own_prev, (opp_prev * (NP + 1) + own_prev) * NP + m),
                'seq': (H[:, ii].view(np.int64), H[:, ii + 1].view(np.int64))}
        self.ctx = np.zeros((N, len(CFAMS), K), np.int32)              # column ids
        self.pair = np.zeros((N, len(CFAMS), K), np.int32)
        self.col_fam, self.col_is_pair, pop = [], [], []
        off = 0
        for fi, fam in enumerate(CFAMS):
            ck, pk = keys[fam]
            cu, cinv, ccnt = np.unique(np.ascontiguousarray(ck).ravel(), return_inverse=True, return_counts=True)
            pu, pinv, pcnt = np.unique(np.ascontiguousarray(pk).ravel(), return_inverse=True, return_counts=True)
            self.ctx[:, fi, :] = (off + cinv).reshape(N, K)
            self.pair[:, fi, :] = (off + len(cu) + pinv).reshape(N, K)
            ctx_of_pair = np.zeros(len(pu), np.int64)
            ctx_of_pair[pinv] = cinv
            pop.append(np.ones(len(cu)))                               # unused for context columns
            pop.append(pcnt / ccnt[ctx_of_pair])                       # P_pop(move | context)
            self.col_fam += [np.full(len(cu) + len(pu), fi, np.int8)]
            self.col_is_pair += [np.zeros(len(cu), bool), np.ones(len(pu), bool)]
            off += len(cu) + len(pu)
        self.V = off
        self.col_fam = np.concatenate(self.col_fam)
        self.col_is_pair = np.concatenate(self.col_is_pair)
        self.ppop = np.concatenate(pop)

    def rows(self, sides, Kq=None):
        """int64 [len(sides), 2 * F * Kq] column ids (contexts and pairs) of the first Kq own moves."""
        Kq = self.K if Kq is None else Kq
        return np.concatenate([self.ctx[sides][:, :, :Kq].reshape(len(sides), -1),
                               self.pair[sides][:, :, :Kq].reshape(len(sides), -1)], 1).astype(np.int64)


class CondMatcher:
    """score(side, profile) = sum_fam w_f * sum_j [ log1p(c(ctx, move) / (mu_f * P_pop(move | ctx))) - log1p(c(ctx) / mu_f) ]"""

    def __init__(self, tok, side_ids, groups, n_groups, mu=3.0, weights=None, Kq=None):
        F = len(CFAMS)
        w = np.ones(F, np.float32) if weights is None else np.asarray(weights, np.float32)
        mu = np.full(F, mu, np.float32) if np.isscalar(mu) else np.asarray(mu, np.float32)
        self.tok, self.Kq = tok, Kq
        C = count_matrix(tok.rows(side_ids, Kq), groups, n_groups, tok.V).tocsr()
        C.sum_duplicates()
        fam = tok.col_fam[C.indices]
        isp = tok.col_is_pair[C.indices]
        d = np.where(isp, np.log1p(C.data / (mu[fam] * tok.ppop[C.indices])), -np.log1p(C.data / mu[fam])) * w[fam]
        C.data = d.astype(np.float32)
        C.eliminate_zeros()
        self.LT = C.T.tocsr()
        self.n_profiles = n_groups

    def scores(self, side_ids):
        tk = self.tok.rows(side_ids, self.Kq)
        M, T = tk.shape
        Q = sp.csr_matrix((np.ones(M * T, np.float32), (np.repeat(np.arange(M), T), tk.ravel())), shape=(M, self.LT.shape[0]))
        return np.asarray((Q @ self.LT).todense())


def first_plies(moves, starts, n):
    idx = np.asarray(starts, np.int64)[:, None] + np.arange(n)[None, :]
    return np.asarray(moves)[idx].astype(np.int16)


def topk(S, k):
    """Top-k per row of a dense score matrix: (idx [M, k], val [M, k]) sorted descending."""
    part = np.argpartition(-S, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(S, part, 1)
    o = np.argsort(-val, axis=1)
    return np.take_along_axis(part, o, 1), np.take_along_axis(val, o, 1)


def load_train():
    g = pd.read_csv(os.path.join(DATA, 'train_games.csv'), usecols=['gid', 'level', 'player_id', 'color', 'n_moves', 'start'])
    hd = pd.read_csv(os.path.join(DATA, 'train_hd.csv'))
    g = g.merge(hd, on='gid', how='left')
    assert (g['gid'].to_numpy() == np.arange(len(g))).all()
    g['y'] = g['level'].map({l: i for i, l in enumerate(LEVELS)}).astype(int)
    mv = np.load(os.path.join(DATA, 'train_moves.npy'), mmap_mode='r')
    return g, mv


def load_test():
    g = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['gid', 'question_id', 'test_split', 'num_games', 'k', 'color', 'n_moves', 'start', 'hd'])
    mv = np.load(os.path.join(DATA, 'test_moves.npy'), mmap_mode='r')
    return g, mv


def gsim_draws(g, part, R=20, seed=20, per_level=40):
    """Pseudo-test inside the gallery: `per_level` gallery players per level (>= 20 HD<=1 games of one colour, like
    the calib players), each with a pool of <= 30 games of their majority colour, and R test-like draws.
    Returns (player_ids list, draws dict in evalkit format). Deterministic; writes data/oppid/gsim_players.csv."""
    import evalkit as ek
    rng = np.random.default_rng(seed)
    gg = g[(part == 'gallery') & (g['hd'] <= 1).to_numpy()]
    cnt = gg.groupby(['player_id', 'color']).size().unstack(fill_value=0)
    elig = cnt[cnt.max(axis=1) >= 20]
    lev_of = g.drop_duplicates('player_id').set_index('player_id')['y']
    sim_players = []
    for l in range(10):
        ids = np.array(sorted(p for p in elig.index if lev_of[p] == l))
        sim_players += list(rng.choice(ids, per_level, replace=False))
    rows_of = gg.groupby(['player_id', 'color']).indices
    gb, lv = {}, {}
    for p in sim_players:
        c = 'B' if cnt.loc[p, 'B'] >= cnt.loc[p, 'W'] else 'W'
        rows = gg.index.to_numpy()[rows_of[(p, c)]]
        gb[p] = np.sort(rng.choice(rows, min(30, len(rows)), replace=False))
        lv[p] = int(lev_of[p])
    out = os.path.join(DATA, 'oppid')
    os.makedirs(out, exist_ok=True)
    pd.Series(sim_players).to_csv(os.path.join(out, 'gsim_players.csv'), index=False, header=['player_id'])
    return sim_players, ek.draws_for_players(lv, gb, R=R, seed=seed)


def split_players():
    """player_id -> one of gallery / calib / dev / holdout."""
    p = pd.read_csv(os.path.join(DATA, 'players_v2.csv'))
    c = pd.read_csv(os.path.join(ROOT, 'logs', 'trials', 'rank-015-permove', 'calib_players.csv'))
    s = p.set_index('player_id')['split'].replace({'train_v2': 'gallery'})
    assert set(c['player_id']) <= set(s.index[s == 'gallery'])
    s.loc[c['player_id']] = 'calib'
    return s
