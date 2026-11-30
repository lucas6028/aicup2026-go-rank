"""rank-015 permove: game tables, the train / calibration player sets, and position enumeration.

Training games = train_v2 players (data/players_v2.csv) minus the calibration players, a fixed set of
train_v2 players held out of training and used only to fit the temperature/prior calibrator and to monitor.
Calibration players: per level CALIB_PER_LEVEL players drawn (seed CALIB_SEED) among train_v2 players who have
>= 20 HD<=1 games of one colour (the dev/holdout selection rule, counted on HD<=1 games after amendment A1); their
question colour is the colour with more such games. (A first list counted all games; it was replaced before anything
was fitted on it, because some of its players had almost no HD<=1 games.)
The list is written once to logs/trials/rank-015-permove/calib_players.csv and read back afterwards.
"""
import hashlib
import os

import numpy as np
import pandas as pd

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
K = 10
CALIB_PER_LEVEL = 40
CALIB_SEED = 15


def paths(root):
    return dict(data=os.path.join(root, 'data'),
                trial=os.path.join(root, 'logs', 'trials', 'rank-015-permove'))


def load_train_table(data_dir, hd_path=None):
    """Per-game table. Column hd comes from hd_path, else data/train_hd.csv when it exists (else 0, hd_known False)."""
    if not hd_path and os.path.exists(os.path.join(data_dir, 'train_hd.csv')):
        hd_path = os.path.join(data_dir, 'train_hd.csv')
    g = pd.read_csv(os.path.join(data_dir, 'train_games.csv'),
                    usecols=['gid', 'level', 'player_id', 'color', 'n_moves', 'start'], dtype={'player_id': str})
    p = pd.read_csv(os.path.join(data_dir, 'players_v2.csv'), dtype={'player_id': str}, usecols=['player_id', 'split'])
    g = g.merge(p, on='player_id', how='left', validate='many_to_one')
    assert g.split.notna().all()
    assert (g.gid.to_numpy() == np.arange(len(g))).all(), 'gid must equal the row index'
    g['label'] = g.level.map({lv: i for i, lv in enumerate(LEVELS)}).astype(np.int64)
    g['colour'] = (g.color == 'W').astype(np.int64)
    g['hd'] = 0
    g.attrs['hd_known'] = bool(hd_path)
    if hd_path:
        assert os.path.exists(hd_path), hd_path
        h = pd.read_csv(hd_path, usecols=['gid', 'hd'])
        assert len(h) == len(g) and h.gid.is_unique, "train_hd.csv must cover every training game once"
        g['hd'] = g[['gid']].merge(h, on='gid', how='left')['hd'].fillna(0).astype(np.int64).to_numpy()
    return g


def load_test_table(data_dir):
    t = pd.read_csv(os.path.join(data_dir, 'test_games.csv'),
                    usecols=['gid', 'question_id', 'color', 'n_moves', 'start', 'hd'])
    t['colour'] = (t.color == 'W').astype(np.int64)
    t['label'] = -1
    return t


def calib_players(g, trial_dir):
    """DataFrame player_id, level, colour (B/W), n_colour_games. Built once, then read from the trial folder."""
    path = os.path.join(trial_dir, 'calib_players.csv')
    if os.path.exists(path):
        return pd.read_csv(path, dtype={'player_id': str})
    assert g.attrs.get('hd_known'), 'calibration players are selected on HD<=1 games: needs data/train_hd.csv'
    tr = g[(g.split == 'train_v2') & (g.hd <= 1)]          # eligibility counts HD<=1 games only (amendment A1)
    cnt = tr.groupby(['player_id', 'color']).size().unstack(fill_value=0)
    lev = tr.groupby('player_id')['level'].first()
    best = cnt.idxmax(axis=1)
    nbest = cnt.max(axis=1)
    elig = nbest[nbest >= 20].index
    rng = np.random.default_rng(CALIB_SEED)
    rows = []
    for lv in LEVELS:
        cand = np.array(sorted(p for p in elig if lev[p] == lv))
        pick = rng.choice(cand, CALIB_PER_LEVEL, replace=False)
        rows += [(p, lv, best[p], int(nbest[p])) for p in sorted(pick)]
    out = pd.DataFrame(rows, columns=['player_id', 'level', 'colour', 'n_colour_games'])
    out.to_csv(path, index=False, lineterminator='\n')
    return out


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def split_gids(g, trial_dir, drop_hd2=True):
    """(train_gids, calib_gids) as int64 arrays; asserts the calibration players are train_v2 and disjoint.
    drop_hd2: leave out HD>=2 games (their records lack the handicap stones, so the boards are wrong; test has
    HD 0/1 only; protocol amendment A1)."""
    cp = calib_players(g, trial_dir)
    cset = set(cp.player_id)
    tr = g[g.split == 'train_v2']
    assert cset <= set(tr.player_id), 'calibration players must be train_v2'
    if drop_hd2:
        assert g.attrs.get('hd_known'), 'drop_hd2 needs data/train_hd.csv'
        tr = tr[tr.hd <= 1]
    train = tr.loc[~tr.player_id.isin(cset), 'gid'].to_numpy(np.int64)
    calib = tr.loc[tr.player_id.isin(cset), 'gid'].to_numpy(np.int64)
    assert not (set(g.player_id[train]) & cset)
    return train, calib


def calib_core(g, trial_dir, core_max=30):
    """{player_id: sorted gids}: each calibration player's question-colour games, at most core_max of them
    (seeded per player, the core-pool rule of rank-012). Used for the calibration draws (and pilot inference)."""
    cp = calib_players(g, trial_dir)
    out = {}
    sub = g[g.player_id.isin(set(cp.player_id)) & (g.hd <= 1)]          # HD>=2 excluded (amendment A1)
    by = {k: np.sort(v.to_numpy()) for k, v in sub.groupby(['player_id', 'color']).gid}
    for i, (p, c) in enumerate(sorted(zip(cp.player_id, cp.colour))):
        gg = by[(p, c)]
        if len(gg) > core_max:
            gg = np.sort(np.random.default_rng([CALIB_SEED, i]).choice(gg, core_max, replace=False))
        out[p] = gg
    return out


def own_positions(n_moves, colour):
    """All (game index, t) pairs where the game's target colour is to move: t = colour, colour+2, ... < n."""
    n_moves = np.asarray(n_moves, np.int64)
    colour = np.asarray(colour, np.int64)
    cnt = (n_moves - colour + 1) // 2
    gi = np.repeat(np.arange(len(n_moves)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    t = colour[gi] + 2 * off
    return gi, t


def compact(moves, cap, start, n_moves):
    """Copy the selected games into fresh contiguous arrays; returns (moves, cap, new_start)."""
    start = np.asarray(start, np.int64)
    n_moves = np.asarray(n_moves, np.int64)
    new_start = np.concatenate([[0], np.cumsum(n_moves)[:-1]])
    idx = np.repeat(start - new_start, n_moves) + np.arange(n_moves.sum())
    return np.asarray(moves[idx]), np.asarray(cap[idx]), new_start
