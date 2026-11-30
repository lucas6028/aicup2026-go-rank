"""rank-017: cheap per-game hand features of the target player's own moves (rank-010 §6), cached per group.

Features (one row per game, target colour = the game's `color`):
    line1, line2  share of own moves on the 1st / 2nd line
    dist          mean Chebyshev distance of an own move to the opponent's previous move
    far           share of those >= 5 away (tenuki-like)
    n_moves       game length
    last          1 if the target made the last move
    hd1           1 if HD == 1 (training: data/train_hd.csv; test: the hd column of test_games.csv)
The move statistics come from preprocess._game_stats (rank-010 code, cross-checked there against a plain loop).

Groups cached in data/stack/hand_<group>.npz (gid int64 [N], feat float32 [N,7], names):
    dev, holdout   all games of the split's players (players_v2.csv), any colour
    calib          all games of the 400 calib players (rank-015 calib_players.csv)
    test           all 10,000 test games (gid of test_games.csv)

    python -X utf8 src/handfeat.py build      # all four groups
    python -X utf8 src/handfeat.py check      # plain-loop cross-check on 150 random train + 50 test games
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess as pp  # noqa: E402  (rank-010 _game_stats; import has no side effects)
from go_data import GameStore  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
STACK = os.path.join(DATA, 'stack')
CALIB_PLAYERS = os.path.join(ROOT, 'logs', 'trials', 'rank-015-permove', 'calib_players.csv')
NAMES = ['line1', 'line2', 'dist', 'far', 'n_moves', 'last', 'hd1']
GROUPS = ('dev', 'holdout', 'calib', 'test')


def _train_table():
    g = pd.read_csv(os.path.join(DATA, 'train_games.csv'), usecols=['gid', 'player_id', 'color', 'n_moves', 'start'],
                    dtype={'player_id': str})
    hd = pd.read_csv(os.path.join(DATA, 'train_hd.csv')).set_index('gid')['hd']
    g['hd'] = g['gid'].map(hd)
    assert g['hd'].notna().all() and (g['hd'] >= 0).all(), 'train_hd.csv must cover every training game'
    return g


def group_games(group):
    """(kind, games DataFrame with gid, color, n_moves, start, hd) for a cache group."""
    if group == 'test':
        t = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['gid', 'color', 'n_moves', 'start', 'hd'])
        return 'test', t
    g = _train_table()
    if group == 'calib':
        pids = set(pd.read_csv(CALIB_PLAYERS, dtype={'player_id': str}).player_id)
    else:
        p = pd.read_csv(os.path.join(DATA, 'players_v2.csv'), dtype={'player_id': str})
        pids = set(p.loc[p.split == group, 'player_id'])
    return 'train', g[g.player_id.isin(pids)].reset_index(drop=True)


def compute(kind, g):
    """[N,7] float64 hand features for the rows of g (columns gid, color, n_moves, start, hd)."""
    s = pp._game_stats(kind, g)
    out = np.column_stack([s['own_line1'], s['own_line2'], s['own_dist'], s['own_far'],
                           g['n_moves'].to_numpy(float), s['last_mover'].astype(float),
                           (g['hd'].to_numpy() == 1).astype(float)])
    assert np.isfinite(out).all()
    return out


def path(group):
    return os.path.join(STACK, 'hand_%s.npz' % group)


def build(groups=GROUPS):
    os.makedirs(STACK, exist_ok=True)
    for grp in groups:
        t0 = time.time()
        kind, g = group_games(grp)
        f = compute(kind, g)
        np.savez(path(grp), gid=g['gid'].to_numpy(np.int64), feat=f.astype(np.float32), names=np.array(NAMES))
        print('hand_%s: %d games, %.1f s; means %s' % (grp, len(g), time.time() - t0,
              ' '.join('%s=%.3f' % (n, v) for n, v in zip(NAMES, f.mean(0)))), flush=True)


_mem = {}


def load(group):
    """{'gid', 'feat', 'names'} of a cached group (builds it if missing)."""
    if group not in _mem:
        if not os.path.exists(path(group)):
            build([group])
        z = np.load(path(group))
        _mem[group] = {k: z[k] for k in z.files}
    return _mem[group]


def _plain(moves, colour):
    """Reference implementation by a plain loop for one game."""
    own_i = [i for i in range(len(moves)) if (i % 2) == colour]
    line = lambda m: min(m % 19, 18 - m % 19, m // 19, 18 - m // 19) + 1   # noqa: E731
    l1 = np.mean([line(moves[i]) == 1 for i in own_i])
    l2 = np.mean([line(moves[i]) == 2 for i in own_i])
    ds = [max(abs(moves[i] % 19 - moves[i - 1] % 19), abs(moves[i] // 19 - moves[i - 1] // 19)) for i in own_i if i >= 1]
    return [l1, l2, np.mean(ds), np.mean([d >= 5 for d in ds]), len(moves), float((len(moves) - 1) % 2 == colour)]


def check(seed=0):
    rng = np.random.default_rng(seed)
    bad = 0
    for kind, n in (('train', 150), ('test', 50)):
        if kind == 'train':
            g = _train_table()
        else:
            g = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['gid', 'color', 'n_moves', 'start', 'hd'])
        idx = rng.choice(len(g), n, replace=False)
        idx = np.concatenate([idx, [int(g.n_moves.idxmin()), int(g.n_moves.idxmax())]])
        sub = g.iloc[idx].reset_index(drop=True)
        f = compute(kind, sub)
        st = GameStore(kind)
        for i, r in sub.iterrows():
            mv, _ = st.game(r.start, r.n_moves)
            ref = _plain(mv.astype(int).tolist(), int(r.color == 'W'))
            ref.append(float(r.hd == 1))
            if not np.allclose(f[i], ref, atol=1e-9):
                bad += 1
                print('MISMATCH', kind, r.gid, f[i], ref)
        print('%s: %d games checked (incl. shortest and longest)' % (kind, len(sub)))
    print('handfeat check: %d mismatches -> %s' % (bad, 'PASS' if bad == 0 else 'FAIL'))
    return bad == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['build', 'check'])
    ap.add_argument('--groups', nargs='*', default=list(GROUPS))
    a = ap.parse_args()
    if a.cmd == 'build':
        build(a.groups)
    else:
        sys.exit(0 if check() else 1)


if __name__ == '__main__':
    main()
