"""Packed Go games for the rank task: SGF parsing, capture replay, plane rendering, loaders.

`src/preprocess.py build` writes these files under Task2_Project/data/ (git-ignored):

    train_moves.npy   int16 [total moves]  one point per move, in game order
    train_cap.npy     int16 [total moves]  for each move, the index (within its game) of the move
                                           that removed that stone; n_moves if it is never removed;
                                           its own index for a pass or a suicided stone
    train_games.csv   one row per training game, in train_D ... train_6D file order
    test_moves.npy, test_cap.npy, test_games.csv   the same for the 10,000 test games

`preprocess.py split` adds players.csv (player_id, level, n_games, split = train/val),
train_drop.csv (games kept out of both splits, with a reason) and val_questions.csv:
the rank-007 held-out questions of the val players, in rank-007's format (one row per
question, one colour, 5-20 games drawn like the test set, given as `train_<LEVEL>:<row>`
references rather than SGF columns; heldout_questions.load_heldout reads it).

Point encoding is the same as Task1_Project/src/sgf_utils.py: pt = y*19 + x in SGF
coordinates (x = first letter, left to right; y = second letter, top to bottom),
PASS = 361. Every game is black-first and alternating (asserted at build time), so the
colour of move i is black when i is even.

A game's stones, with the moves that place and remove them, are enough to rebuild any
board in the game, so the model input is rendered in the data loader rather than
stored. `render_tutorial` gives the official tutorial's 500-plane input bit-exact; the
check lives in `preprocess.py check`.

Usage:
    from go_data import load_games, GameStore, render_tutorial
    games = load_games('train')                  # DataFrame, includes the `split` column
    store = GameStore('train')
    moves, cap = store.game(games.start[i], games.n_moves[i])
    x = render_tutorial(moves, cap)              # uint8 (500, 19, 19)
    ds = RankGames('train')                      # (planes, label, colour) per game, for a DataLoader
"""
import hashlib
import os
import re

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
SIZE = 19
NPT = SIZE * SIZE
PASS = 361
LETTERS = 'abcdefghijklmnopqrs'
_L2I = {c: i for i, c in enumerate(LETTERS)}

# Exactly what the official files contain: root with SZ[19] (and HD[n] on test), then moves.
STRICT_RE = re.compile(r'\(;SZ\[19\](?:HD\[(\d+)\])?((?:;[BW]\[(?:[a-s]{2})?\])*)\)\s*')
MOVE_RE = re.compile(r';([BW])\[([a-t]{0,2})\]')
PROP_RE = re.compile(r'(?<![A-Za-z])([A-Z]{1,2})\[')
HD_RE = re.compile(r'HD\[(\d+)\]')

_NEIGH = []
for _p in range(NPT):
    _y, _x = divmod(_p, SIZE)
    _NEIGH.append(tuple(q for q, ok in ((_p - SIZE, _y > 0), (_p + SIZE, _y < SIZE - 1),
                                        (_p - 1, _x > 0), (_p + 1, _x < SIZE - 1)) if ok))
_NEIGH = tuple(_NEIGH)

# point -> flat index of the tutorial's board_np. utils.SGFParseRankPrediction writes
# board_np[y, x] = board.get(x, y) with sgfmill (row, col), so board_np[col, row] where
# col = SGF x and row = 18 - SGF y (sgfmill rows count from the bottom).
TUT_INDEX = np.array([(p % SIZE) * SIZE + (SIZE - 1 - p // SIZE) for p in range(NPT)] + [-1],
                     np.int64)


class IllegalMove(ValueError):
    pass


def sgf_to_pt(s):
    if s == '' or s == 'tt':
        return PASS
    return _L2I[s[1]] * SIZE + _L2I[s[0]]


def _dead_group(board, start):
    """Stones of start's group if it has no liberty, else None (stops at the first liberty)."""
    colour = board[start]
    seen = {start}
    stack = [start]
    while stack:
        p = stack.pop()
        for q in _NEIGH[p]:
            v = board[q]
            if v == 0:
                return None
            if v == colour and q not in seen:
                seen.add(q)
                stack.append(q)
    return seen


def replay(pts, colours):
    """Play the moves with sgfmill's rules and return (cap, n_captured, n_suicide).

    sgfmill (Board.play): place the stone, remove opponent groups left without a
    liberty; if none was removed and the new stone's group has no liberty, remove that
    group (suicide is allowed). No ko check. Playing on an occupied point raises.
    colours: 1 = black, 2 = white.
    """
    n = len(pts)
    board = [0] * NPT
    placed_at = [0] * NPT
    cap = [n] * n
    n_captured = n_suicide = 0
    for i in range(n):
        p = pts[i]
        if p == PASS:
            cap[i] = i
            continue
        if board[p]:
            raise IllegalMove('move %d plays on an occupied point %d' % (i, p))
        c = colours[i]
        board[p] = c
        placed_at[p] = i
        opp = 3 - c
        took = False
        for q in _NEIGH[p]:
            if board[q] == opp:
                g = _dead_group(board, q)
                if g:
                    for r in g:
                        board[r] = 0
                        cap[placed_at[r]] = i
                    n_captured += len(g)
                    took = True
        if not took:
            g = _dead_group(board, p)
            if g:
                for r in g:
                    board[r] = 0
                    cap[placed_at[r]] = i
                n_suicide += len(g)
    return cap, n_captured, n_suicide


def parse_game(sgf):
    """Parse one official single-line SGF and replay it.

    Returns a dict: pts, cap (lists), n_moves, n_pass, hd (-1 when absent), strict
    (matches the official format exactly), black_first, alternating, illegal (message or
    ''), n_captured, n_suicide, other_props (sorted property names besides SZ/HD/B/W),
    h64 (signed 64-bit hash of the move sequence).
    """
    m = STRICT_RE.fullmatch(sgf)
    if m:
        hd = int(m.group(1)) if m.group(1) is not None else -1
        pairs = MOVE_RE.findall(m.group(2))
        other = ''
    else:
        h = HD_RE.search(sgf)
        hd = int(h.group(1)) if h else -1
        pairs = MOVE_RE.findall(sgf)
        other = ','.join(sorted(set(PROP_RE.findall(sgf)) - {'SZ', 'HD', 'B', 'W'}))
    pts = [sgf_to_pt(s) for _, s in pairs]
    colours = [1 if c == 'B' else 2 for c, _ in pairs]
    n = len(pts)
    black_first = n > 0 and colours[0] == 1
    alternating = all(colours[i] == (1 if i % 2 == 0 else 2) for i in range(n)) if black_first else False
    illegal = ''
    try:
        cap, n_captured, n_suicide = replay(pts, colours)
    except IllegalMove as e:
        cap, n_captured, n_suicide, illegal = [n] * n, 0, 0, str(e)
    h64 = int.from_bytes(hashlib.blake2b(np.asarray(pts, np.int16).tobytes(), digest_size=8).digest(),
                         'little', signed=True)
    return {'pts': pts, 'cap': cap, 'n_moves': n, 'n_pass': pts.count(PASS), 'hd': hd,
            'strict': bool(m), 'black_first': black_first, 'alternating': alternating,
            'illegal': illegal, 'n_captured': n_captured, 'n_suicide': n_suicide,
            'other_props': other, 'h64': h64}


def render_tutorial(moves, cap, history=250):
    """The tutorial model input, bit-exact with utils.SGFParseRankPrediction(history).

    Boards are states 0..n (state 0 is the empty root board, state t follows move t-1);
    the last `history` states are kept and front-padded with empty boards. Plane 2r holds
    black stones of row r, plane 2r+1 white. Returns uint8 (2*history, 19, 19).
    """
    moves = np.asarray(moves, np.int64)
    cap = np.asarray(cap, np.int64)
    n = len(moves)
    off = n + 1 - history                  # output row r shows state r + off
    i = np.arange(n)
    lo = np.clip(i + 1 - off, 0, history)  # the stone of move i is on boards i+1 .. cap[i]
    hi = np.clip(cap + 1 - off, 0, history)
    ok = (moves != PASS) & (lo < hi)
    colour = (i & 1)[ok]
    pt = TUT_INDEX[moves[ok]]
    diff = np.zeros((history + 1, 2, NPT), np.int16)
    np.add.at(diff, (lo[ok], colour, pt), 1)
    np.add.at(diff, (hi[ok], colour, pt), -1)
    planes = np.cumsum(diff[:history], axis=0, dtype=np.int16)
    return planes.astype(np.uint8).reshape(2 * history, SIZE, SIZE)


class GameStore:
    """Memory-mapped move and capture arrays for 'train' or 'test'."""

    def __init__(self, kind, data_dir=DATA):
        self.moves = np.load(os.path.join(data_dir, '%s_moves.npy' % kind), mmap_mode='r')
        self.cap = np.load(os.path.join(data_dir, '%s_cap.npy' % kind), mmap_mode='r')

    def game(self, start, n_moves):
        s, e = int(start), int(start) + int(n_moves)
        return np.asarray(self.moves[s:e]), np.asarray(self.cap[s:e])


class RankGames:
    """Map-style dataset over one training split ('train' or 'val'; 'drop' rows are never used).

    Item i -> (planes uint8 (2*history, 19, 19), label 0..9, colour 0 = black / 1 = white,
    the side whose rank the label is). Works as a torch DataLoader dataset as is. The
    arrays are opened lazily in each worker, because pickling a memmap copies it.
    """

    def __init__(self, split='train', history=250, data_dir=DATA):
        g = load_games('train', data_dir)
        assert g['split'].notna().all(), 'run `preprocess.py split` first'
        g = g[g['split'] == split]
        self.gid = g['gid'].to_numpy(np.int64)
        self.start = g['start'].to_numpy(np.int64)
        self.n_moves = g['n_moves'].to_numpy(np.int64)
        self.label = g['level'].map({lv: i for i, lv in enumerate(LEVELS)}).to_numpy(np.int64)
        self.colour = (g['color'] == 'W').to_numpy(np.int64)
        self.history, self.data_dir, self._store = history, data_dir, None

    def __len__(self):
        return len(self.gid)

    def __getitem__(self, i):
        if self._store is None:
            self._store = GameStore('train', self.data_dir)
        x = render_tutorial(*self._store.game(self.start[i], self.n_moves[i]), history=self.history)
        return x, self.label[i], self.colour[i]

    def __getstate__(self):
        s = self.__dict__.copy()
        s['_store'] = None
        return s


def load_games(kind, data_dir=DATA):
    """Per-game table. For 'train', joins players.csv so each game has its `split`."""
    import pandas as pd
    g = pd.read_csv(os.path.join(data_dir, '%s_games.csv' % kind),
                    dtype={'player_id': str, 'game_id': str, 'other_props': str, 'illegal': str},
                    keep_default_na=False)
    if kind == 'train':
        sp = os.path.join(data_dir, 'players.csv')
        if os.path.exists(sp):
            p = pd.read_csv(sp, dtype={'player_id': str}, usecols=['player_id', 'split'])
            g = g.merge(p, on='player_id', how='left', validate='many_to_one')
            drop = os.path.join(data_dir, 'train_drop.csv')
            if os.path.exists(drop):
                d = pd.read_csv(drop, usecols=['gid', 'reason'])
                g = g.merge(d, on='gid', how='left')
                g['split'] = np.where(g['reason'].notna(), 'drop', g['split'])
                g = g.drop(columns='reason')
    return g
