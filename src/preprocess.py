"""Task 2 data preprocessing: pack the games, audit them, split players, check the renderer.

Steps (run from Task2_Project/, in this order; outputs go to data/, which git ignores):

    python -I -X utf8 src\\preprocess.py build    # ~5 min: 1M training + 10k test games -> data/*.npy, *_games.csv
    python -I -X utf8 src\\preprocess.py audit    # ~1 min: data checks and distributions -> data/audit.txt
    python -I -X utf8 src\\preprocess.py split    # seconds: player-disjoint train/val -> data/players.csv, val_questions.csv, train_drop.csv
    python -I -X utf8 src\\preprocess.py check    # renderer == tutorial parser; train_moves == Task1 moves.bin; optional model check

`check --model` also pushes the 10,000 test games through best_model.pth from the packed
data and compares with the saved S002 logits (needs torch and a GPU, ~2 min).

Format of the packed data and the loaders: see src/go_data.py.
"""
import argparse
import array
import csv
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from go_data import DATA, LEVELS, PASS, ROOT, GameStore, load_games, parse_game, render_tutorial  # noqa: E402

TRAIN_DIR = os.path.join(ROOT, 'tutorial', 'training')
TEST_DIR = os.path.normpath(os.path.join(ROOT, '..', 'Go_Dataset', 'task2_tests'))
HELDOUT_CSV = os.path.join(ROOT, 'logs', 'trials', 'rank-007-heldout-questions', 'heldout_questions.csv')
TASK1_DATA = os.path.normpath(os.path.join(ROOT, '..', 'Task1_Project', 'data'))

PARSE_COLS = ['n_moves', 'n_pass', 'hd', 'strict', 'black_first', 'alternating', 'illegal',
              'n_captured', 'n_suicide', 'other_props', 'h64']


def _parse_row(g):
    return [g['n_moves'], g['n_pass'], g['hd'], int(g['strict']), int(g['black_first']),
            int(g['alternating']), g['illegal'], g['n_captured'], g['n_suicide'],
            g['other_props'], g['h64']]


# ----------------------------------------------------------------------------- build
def _build_level(job):
    lv, path, tmp = job
    csv.field_size_limit(10 ** 8)
    t0 = time.time()
    pts, caps, rows = array.array('h'), array.array('h'), []
    with open(path, newline='', encoding='utf-8') as fh:
        for row, r in enumerate(csv.DictReader(fh)):
            g = parse_game(r['sgf_content'])
            pts.extend(g['pts'])
            caps.extend(g['cap'])
            rows.append([lv, row, r['player_id'], r['game_id'], r['rank'], r['color']] + _parse_row(g))
    np.save(os.path.join(tmp, 'train_%s_moves.npy' % lv), np.frombuffer(pts, np.int16))
    np.save(os.path.join(tmp, 'train_%s_cap.npy' % lv), np.frombuffer(caps, np.int16))
    pd.DataFrame(rows, columns=['level', 'row', 'player_id', 'game_id', 'rank', 'color'] + PARSE_COLS) \
        .to_pickle(os.path.join(tmp, 'train_%s_games.pkl' % lv))
    return lv, len(rows), len(pts), time.time() - t0


def _concat(kind, parts, out_dir):
    """parts: list of (games DataFrame, moves array, cap array) in final order."""
    total = sum(len(m) for _, m, _ in parts)
    mv = np.lib.format.open_memmap(os.path.join(out_dir, '%s_moves.npy' % kind), 'w+', np.int16, (total,))
    cp = np.lib.format.open_memmap(os.path.join(out_dir, '%s_cap.npy' % kind), 'w+', np.int16, (total,))
    frames, pos = [], 0
    for g, m, c in parts:
        assert len(m) == len(c) == int(g['n_moves'].sum())
        mv[pos:pos + len(m)] = m
        cp[pos:pos + len(c)] = c
        g = g.copy()
        g['start'] = pos + np.concatenate([[0], np.cumsum(g['n_moves'].to_numpy())[:-1]]).astype(np.int64)
        frames.append(g)
        pos += len(m)
    mv.flush(); cp.flush()
    del mv, cp
    games = pd.concat(frames, ignore_index=True)
    games.insert(0, 'gid', np.arange(len(games)))
    games.to_csv(os.path.join(out_dir, '%s_games.csv' % kind), index=False, lineterminator='\n')
    return games, total


def build(args):
    from multiprocessing import Pool
    os.makedirs(DATA, exist_ok=True)
    tmp = os.path.join(DATA, 'tmp_build')
    os.makedirs(tmp, exist_ok=True)
    t0 = time.time()

    jobs = [(lv, os.path.join(TRAIN_DIR, 'train_%s.csv' % lv), tmp) for lv in LEVELS]
    for _, p, _ in jobs:
        assert os.path.exists(p), p
    with Pool(args.nproc) as pool:
        for lv, n, nm, dt in pool.imap_unordered(_build_level, jobs):
            print('  train_%-2s %7d games %9d moves  %.0f s' % (lv, n, nm, dt), flush=True)
    parts = [(pd.read_pickle(os.path.join(tmp, 'train_%s_games.pkl' % lv)),
              np.load(os.path.join(tmp, 'train_%s_moves.npy' % lv)),
              np.load(os.path.join(tmp, 'train_%s_cap.npy' % lv))) for lv in LEVELS]
    games, total = _concat('train', parts, DATA)
    del parts
    print('train: %d games, %d moves, %.0f s' % (len(games), total, time.time() - t0), flush=True)
    for lv in LEVELS:
        for suf in ('moves.npy', 'cap.npy', 'games.pkl'):
            os.remove(os.path.join(tmp, 'train_%s_%s' % (lv, suf)))
    os.rmdir(tmp)

    rows, pts, caps = [], array.array('h'), array.array('h')
    for tsplit in ('public', 'private'):
        d = pd.read_csv(os.path.join(TEST_DIR, 'rank_prediction_test_%s.csv' % tsplit), dtype=str,
                        keep_default_na=False)
        for _, r in d.iterrows():
            ng = int(r['num_games'])
            for k in range(1, 21):
                s = r['sgf_%d' % k].strip()
                if k > ng:
                    assert s == '' and r['color_%d' % k].strip() == '', (r['question_id'], k)
                    continue
                g = parse_game(s)
                pts.extend(g['pts'])
                caps.extend(g['cap'])
                rows.append([r['question_id'], tsplit, ng, k, r['color_%d' % k]] + _parse_row(g))
    tg = pd.DataFrame(rows, columns=['question_id', 'test_split', 'num_games', 'k', 'color'] + PARSE_COLS)
    tg, ttotal = _concat('test', [(tg, np.frombuffer(pts, np.int16), np.frombuffer(caps, np.int16))], DATA)
    print('test: %d questions, %d games, %d moves' % (tg['question_id'].nunique(), len(tg), ttotal))

    for kind, g in (('train', games), ('test', tg)):
        bad = g[(g['strict'] == 0) | (g['black_first'] == 0) | (g['alternating'] == 0) | (g['illegal'] != '')]
        print('%s: %d games outside the official format / not black-first alternating / illegal' % (kind, len(bad)))
        if len(bad):
            print(bad.head(10).to_string())
    print('done %.0f s' % (time.time() - t0))


# ----------------------------------------------------------------------------- audit
def _q(s, qs=(0, .01, .1, .5, .9, .99, 1)):
    return ' '.join('%g' % v for v in np.quantile(s, qs))


def audit(args):
    out = []

    def p(*a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        out.append(line)

    g = load_games('train')
    t = load_games('test')
    p('# Task 2 data audit (src/preprocess.py audit)')
    p('quantiles below are 0/1/10/50/90/99/100%')

    p('\n## 1. Format')
    for kind, d in (('train', g), ('test', t)):
        p('%s: %d games | official format %d | black first %d | alternating %d | illegal %d | passes %d | '
          'other SGF properties %d | suicides %d' % (
              kind, len(d), d.strict.sum(), d.black_first.sum(), d.alternating.sum(),
              (d.illegal != '').sum(), d.n_pass.sum(), (d.other_props != '').sum(), d.n_suicide.sum()))
    p('train HD values', g.hd.value_counts().to_dict(), '| test HD values', t.hd.value_counts().to_dict())
    p('train rank column == file level:', bool((g['rank'] == g['level']).all()))

    p('\n## 2. Players')
    lv_per_player = g.groupby('player_id')['level'].nunique()
    p('players %d | in more than one level %d' % (len(lv_per_player), int((lv_per_player > 1).sum())))
    per = g.groupby(['level', 'player_id']).size().rename('n').reset_index()
    pc = g.groupby(['level', 'player_id', 'color']).size().unstack(fill_value=0)
    p('level  players  games/player: min median mean max | players with >=20 games of one colour | games W share')
    for lv in LEVELS:
        n = per[per.level == lv]['n']
        c = pc.loc[lv]
        p('%-3s %6d   %4d %6.0f %6.1f %5d | %5d | %.3f' % (
            lv, len(n), n.min(), n.median(), n.mean(), n.max(), int((c.max(axis=1) >= 20).sum()),
            (g[g.level == lv].color == 'W').mean()))
    tq = t.groupby('question_id').agg(n=('k', 'size'), colours=('color', 'nunique'),
                                      hd1=('hd', lambda s: (s == 1).mean()))
    p('test: %d questions | games per question %s | questions with mixed colour %d | W share %.3f' % (
        len(tq), _q(tq.n), int((tq.colours > 1).sum()), (t.color == 'W').mean()))

    p('\n## 3. Game length (moves)')
    for lv in LEVELS:
        p('train %-3s %s | mean %.1f' % (lv, _q(g[g.level == lv].n_moves), g[g.level == lv].n_moves.mean()))
    p('train all %s | mean %.1f' % (_q(g.n_moves), g.n_moves.mean()))
    p('test  all %s | mean %.1f' % (_q(t.n_moves), t.n_moves.mean()))
    p('test HD0 %s | HD1 %s' % (_q(t[t.hd == 0].n_moves), _q(t[t.hd == 1].n_moves)))
    p('train games longer than the longest test game (%d): %d (%.4f%%)' % (
        t.n_moves.max(), int((g.n_moves > t.n_moves.max()).sum()), 100 * (g.n_moves > t.n_moves.max()).mean()))
    hist_bins = np.arange(100, 460, 20)
    a = np.histogram(g.n_moves, hist_bins)[0] / len(g)
    b = np.histogram(t.n_moves, hist_bins)[0] / len(t)
    p('share per 20-move bin from 100 (train | test):')
    p('  ' + ' '.join('%d:%.3f|%.3f' % (lo, x, y) for lo, x, y in zip(hist_bins, a, b)))

    p('\n## 4. Captures per game (stones removed)')
    for lv in LEVELS:
        d = g[g.level == lv]
        p('train %-3s median %3.0f mean %5.1f | games with no capture %.3f' % (
            lv, d.n_captured.median(), d.n_captured.mean(), (d.n_captured == 0).mean()))
    p('test      median %3.0f mean %5.1f | games with no capture %.3f' % (
        t.n_captured.median(), t.n_captured.mean(), (t.n_captured == 0).mean()))

    p('\n## 5. Duplicate games (identical move sequence)')
    dup = g[g.duplicated('h64', keep=False)].sort_values(['h64', 'gid'])
    grp = dup.groupby('h64')
    p('train: %d games in %d groups of identical moves' % (len(dup), grp.ngroups))
    if len(dup):
        kinds = grp.apply(lambda d: '%s player%s, %s, %s level%s' % (
            d.player_id.nunique(), '' if d.player_id.nunique() == 1 else 's',
            'same colour' if d.color.nunique() == 1 else 'both colours',
            d.level.nunique(), '' if d.level.nunique() == 1 else 's'), include_groups=False)
        p('  kinds:', kinds.value_counts().to_dict())
        p('  group sizes:', grp.size().value_counts().to_dict())
        p('  moves in duplicated games:', _q(dup.n_moves))
    tset = set(t.h64)
    p('test games with the same move sequence as a training game: %d' % int(g.h64.isin(tset).sum()))
    p('test games duplicated inside the test set: %d' % int(t.h64.duplicated(keep=False).sum()))
    p('(no game is listed twice, so no game appears from both sides: the opponent is never a dataset player)')

    _audit_level_signal(p, g, t)

    path = os.path.join(DATA, 'audit.txt')
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(out) + '\n')
    print('wrote', path)


FIRST_KINDS = ['4-4', '3-4', '3-3', '3-5', '4-5', 'other']
_KIND_OF = np.full(100, 5)
_KIND_OF[[33, 23, 22, 24, 34]] = [0, 1, 2, 3, 4]
QUADS = ['upper-right', 'upper-left', 'lower-left', 'lower-right', 'centre line']


def _game_stats(kind, g, chunk=20000):
    """Per-game statistics of the target player's own moves (the side in `color`).

    g: any subset of the games table, in any order; one output row per row of g.
    """
    store = GameStore(kind)
    start = g['start'].to_numpy(np.int64)
    n = g['n_moves'].to_numpy(np.int64)
    tgt = (g['color'] == 'W').to_numpy(np.int64)
    names = ['own_line1', 'own_line2', 'own_dist', 'own_far', 'last_mover', 'first_kind', 'b_first_quad']
    out = {k: np.zeros(len(g)) for k in names}
    for a in range(0, len(g), chunk):
        b = min(a + chunk, len(g))
        cnt, k = n[a:b], b - a
        first = np.concatenate([[0], np.cumsum(cnt)[:-1]])   # where each game starts inside m
        gi = np.repeat(np.arange(k), cnt)
        local = np.arange(int(cnt.sum())) - np.repeat(first, cnt)
        m = np.asarray(store.moves[np.repeat(start[a:b], cnt) + local]).astype(np.int64)
        own = (local & 1) == tgt[a:b][gi]
        x, y = m % 19, m // 19
        line = np.minimum(np.minimum(x, 18 - x), np.minimum(y, 18 - y)) + 1
        n_own = np.bincount(gi, weights=own, minlength=k)
        out['own_line1'][a:b] = np.bincount(gi, weights=own & (line == 1), minlength=k) / n_own
        out['own_line2'][a:b] = np.bincount(gi, weights=own & (line == 2), minlength=k) / n_own
        # distance (Chebyshev) from each own move to the opponent's move just before it
        d = np.maximum(np.abs(x - np.roll(x, 1)), np.abs(y - np.roll(y, 1)))
        resp = own & (local >= 1)
        n_resp = np.bincount(gi, weights=resp, minlength=k)
        out['own_dist'][a:b] = np.bincount(gi, weights=d * resp, minlength=k) / n_resp
        out['own_far'][a:b] = np.bincount(gi, weights=resp & (d >= 5), minlength=k) / n_resp
        out['last_mover'][a:b] = ((cnt - 1) & 1) == tgt[a:b]
        fp = m[first + tgt[a:b]]
        fx, fy = fp % 19, fp // 19
        u, v = np.minimum(fx, 18 - fx), np.minimum(fy, 18 - fy)
        out['first_kind'][a:b] = _KIND_OF[np.minimum(u, v) * 10 + np.maximum(u, v)]
        bp = m[first]
        bx, by = bp % 19, bp // 19
        q = np.where(by < 9, np.where(bx > 9, 0, 1), np.where(bx < 9, 2, 3))
        out['b_first_quad'][a:b] = np.where((bx == 9) | (by == 9), 4, q)
    return pd.DataFrame(out, index=g.index)


def _usual_share(v):
    """Share of the first 10 games in their most common quadrant (NaN under 10 games)."""
    v = v.to_numpy()[:10].astype(int)
    return np.bincount(v).max() / 10 if len(v) == 10 else np.nan


def _audit_level_signal(p, g, t):
    from scipy.stats import spearmanr
    p('\n## 6. Simple per-game signals of level (target player\'s own moves)')
    p('line1/line2: share of own moves on the 1st/2nd line | dist: mean distance (max of dx, dy) to the')
    p('opponent\'s previous move | far: share of own moves >= 5 away from it (tenuki-like) | last: target made')
    p('the last move (in resigned games usually the winner) | first move kind: own first move, from the corner')
    gs = _game_stats('train', g)
    ts = _game_stats('test', t)
    for d, s in ((g, gs), (t, ts)):
        s['n_moves'] = d['n_moves'].to_numpy()
        s['n_captured'] = d['n_captured'].to_numpy()
        for i, kname in enumerate(FIRST_KINDS[:3]):
            s['first_' + kname] = (s['first_kind'] == i).astype(float)
    cols = ['n_moves', 'n_captured', 'own_line1', 'own_line2', 'own_dist', 'own_far', 'last_mover',
            'first_4-4', 'first_3-4', 'first_3-3']
    fmt = {'n_moves': '%6.1f', 'n_captured': '%5.1f', 'own_dist': '%5.2f'}
    p('level ' + ' '.join('%10s' % c for c in cols))
    lvl = g['level'].to_numpy()
    for lv in LEVELS:
        s = gs[lvl == lv]
        p('%-5s ' % lv + ' '.join('%10s' % (fmt.get(c, '%.3f') % s[c].mean()) for c in cols))
    p('test  ' + ' '.join('%10s' % (fmt.get(c, '%.3f') % ts[c].mean()) for c in cols))
    lab = pd.Series(lvl).map({lv: i for i, lv in enumerate(LEVELS)}).to_numpy()
    p('Spearman with level, per game (1M games):')
    p('      ' + ' '.join('%10.3f' % spearmanr(gs[c], lab)[0] for c in cols))
    pm = gs[cols].groupby(g['player_id'].to_numpy()).mean()
    plab = pd.Series(lab).groupby(g['player_id'].to_numpy()).first().reindex(pm.index)
    p('Spearman with level, per player mean (8,007 players; a question averages 5-20 games):')
    p('      ' + ' '.join('%10.3f' % spearmanr(pm[c], plab)[0] for c in cols))

    p('\n## 7. Board orientation (where black plays move 1, SGF coordinates)')
    p('level ' + ' '.join('%12s' % qn for qn in QUADS) + ' | per player: share of their first 10 black games in their usual quadrant')
    blk = (g['color'] == 'B').to_numpy()
    for lv in LEVELS:
        s = gs[lvl == lv]['b_first_quad']
        sh = np.bincount(s.astype(int), minlength=5) / len(s)
        d = gs[(lvl == lv) & blk]
        cons = d.groupby(g.loc[d.index, 'player_id'].to_numpy())['b_first_quad'].agg(
            _usual_share).mean()
        p('%-5s ' % lv + ' '.join('%12.3f' % v for v in sh) + ' | %.3f' % cons)
    sh = np.bincount(ts['b_first_quad'].astype(int), minlength=5) / len(ts)
    p('test  ' + ' '.join('%12.3f' % v for v in sh))
    tb = t[t['color'] == 'B']
    cons = ts.loc[tb.index].groupby(tb['question_id'].to_numpy())['b_first_quad'].agg(
        _usual_share).mean()
    p('test  questions with black target and >= 10 games: %.3f (same 10-game measure)' % cons)


# ----------------------------------------------------------------------------- split
def split(args):
    """Player-disjoint split.

    val players are the rank-007 held-out question players with order < k_level, so the
    rank-007 questions for those players (including rank-008's humanSL pilot, order < 40)
    become the validation questions. k_level is the smallest k >= --min-per-level whose
    players hold at least --val-frac of the level's games.
    """
    g = load_games('train')
    h = pd.read_csv(HELDOUT_CSV, dtype={'player_id': str})
    n_games = g.groupby('player_id').size()
    level_of = g.groupby('player_id')['level'].first()

    val_players, ks = set(), {}
    for lv in LEVELS:
        q = h[h.level == lv].sort_values('order')
        cum = n_games.reindex(q.player_id).to_numpy().cumsum()
        need = args.val_frac * int((g.level == lv).sum())
        k = max(args.min_per_level, int(np.searchsorted(cum, need)) + 1)
        k = min(k, len(q))
        ks[lv] = k
        val_players.update(q.player_id.iloc[:k])

    players = pd.DataFrame({'player_id': n_games.index, 'level': level_of.reindex(n_games.index).to_numpy(),
                            'n_games': n_games.to_numpy()})
    players['split'] = np.where(players.player_id.isin(val_players), 'val', 'train')
    players.to_csv(os.path.join(DATA, 'players.csv'), index=False, lineterminator='\n')

    gs = g.merge(players[['player_id', 'split']], on='player_id')
    drops = []
    # 1) the same move sequence listed under a val player and a training player: drop the training copy
    val_h = set(gs.loc[gs.split == 'val', 'h64'])
    x = gs[(gs.split == 'train') & gs.h64.isin(val_h)]
    drops.append(pd.DataFrame({'gid': x.gid, 'reason': 'same moves as a val game'}))
    # 2) a game repeated under the same player and colour: keep the first copy
    rest = gs[~gs.gid.isin(x.gid)]
    y = rest[rest.duplicated(['player_id', 'color', 'h64'], keep='first')]
    drops.append(pd.DataFrame({'gid': y.gid, 'reason': 'repeat of the same player, colour and moves'}))
    # 3) anything outside the official format or not replayable
    z = gs[(gs.strict == 0) | (gs.black_first == 0) | (gs.alternating == 0) | (gs.illegal != '')]
    drops.append(pd.DataFrame({'gid': z.gid, 'reason': 'nonstandard or illegal'}))
    drop = pd.concat(drops).drop_duplicates('gid')
    drop.to_csv(os.path.join(DATA, 'train_drop.csv'), index=False, lineterminator='\n')

    vq = h[h.player_id.isin(val_players)].copy()
    vq = vq.sort_values(['label', 'order']).reset_index(drop=True)
    vq.to_csv(os.path.join(DATA, 'val_questions.csv'), index=False, lineterminator='\n')

    fin = load_games('train')
    print('val players per level:', ks)
    print('players: train %d, val %d' % ((players.split == 'train').sum(), (players.split == 'val').sum()))
    print('games by split:', fin.split.value_counts().to_dict())
    print('drops by reason:', drop.reason.value_counts().to_dict())
    print('val questions: %d, per level %s, mean games %.2f' % (
        len(vq), vq.level.value_counts().reindex(LEVELS).to_dict(), vq.n_games.mean()))
    tab = fin.groupby(['level', 'split']).size().unstack(fill_value=0).reindex(LEVELS)
    tab['val share'] = (tab['val'] / tab.sum(axis=1)).round(3)
    print(tab.to_string())
    assert not (set(fin.loc[fin.split == 'train', 'player_id']) & set(fin.loc[fin.split == 'val', 'player_id']))
    assert not (set(fin.loc[fin.split == 'train', 'h64']) & set(fin.loc[fin.split == 'val', 'h64']))
    print('asserts passed: no player and no move sequence is in both train and val')


# ----------------------------------------------------------------------------- check
def check(args):
    sys.path.insert(0, os.path.join(ROOT, 'tutorial'))
    from utils import SGFParseRankPrediction
    parser = SGFParseRankPrediction()
    rng = np.random.default_rng(args.seed)
    ok = True

    g = load_games('train')
    t = load_games('test')
    tr, te = GameStore('train'), GameStore('test')

    # 1. renderer vs the tutorial parser on raw SGF text
    pick = np.sort(rng.choice(len(g), args.n_train, replace=False))
    need = {}
    for i in pick:
        need.setdefault(g.level[i], []).append(i)
    bad = 0
    for lv, idx in need.items():
        col = pd.read_csv(os.path.join(TRAIN_DIR, 'train_%s.csv' % lv), usecols=['sgf_content'])['sgf_content']
        for i in idx:
            y, err = parser.features_from_sgf_content(col.iloc[int(g.row[i])])
            x = render_tutorial(*tr.game(g.start[i], g.n_moves[i]))
            bad += err is not None or not np.array_equal(x, y)
        del col
    print('train renderer vs tutorial parser: %d games, %d mismatches' % (len(pick), bad))
    ok &= bad == 0

    tsel = np.concatenate([rng.choice(np.flatnonzero(t.hd == 1), args.n_test // 2, replace=False),
                           rng.choice(np.flatnonzero(t.hd != 1), args.n_test // 2, replace=False)])
    raw = {}
    for tsplit in ('public', 'private'):
        d = pd.read_csv(os.path.join(TEST_DIR, 'rank_prediction_test_%s.csv' % tsplit), dtype=str)
        for _, r in d.iterrows():
            raw[r['question_id']] = r
    bad = 0
    for i in tsel:
        s = raw[t.question_id[i]]['sgf_%d' % t.k[i]]
        assert raw[t.question_id[i]]['color_%d' % t.k[i]] == t.color[i]
        y, err = parser.features_from_sgf_content(s)
        x = render_tutorial(*te.game(t.start[i], t.n_moves[i]))
        bad += err is not None or not np.array_equal(x, y)
    print('test renderer vs tutorial parser: %d games (%d HD[1]), %d mismatches' % (
        len(tsel), int((t.hd[tsel] == 1).sum()), bad))
    ok &= bad == 0

    # 2. move arrays vs Task 1's independent parse of the same CSVs
    t1 = os.path.join(TASK1_DATA, 'moves.bin')
    if os.path.exists(t1):
        a = np.memmap(t1, dtype=np.int16, mode='r')
        same = a.shape == tr.moves.shape and np.array_equal(a, tr.moves)
        idx1 = pd.read_csv(os.path.join(TASK1_DATA, 'index.csv'),
                           usecols=['player_id', 'rank', 'game_id', 'color', 'start', 'n_moves'],
                           dtype={'player_id': str})
        meta = all((idx1[c].to_numpy() == g[c].to_numpy()).all()
                   for c in ('player_id', 'rank', 'game_id', 'color', 'start', 'n_moves'))
        print('train_moves.npy == Task1 moves.bin: %s | metadata == Task1 index.csv: %s' % (same, meta))
        ok &= bool(same and meta)
    else:
        print('Task1 moves.bin not found, skipped')

    # 3. rank-007 question references point at the same games
    h = pd.read_csv(HELDOUT_CSV, dtype={'player_id': str})
    key = {(lv, int(r)): i for i, lv, r in zip(g.gid, g.level, g.row)}
    miss = 0
    for pid, col, refs in zip(h.player_id, h.color, h.games):
        for s in refs.split(';'):
            stem, r = s.rsplit(':', 1)
            gi = key[(stem[len('train_'):], int(r))]
            miss += g.player_id[gi] != pid or g.color[gi] != col
    print('rank-007 game refs resolving to the wrong player or colour: %d' % miss)
    ok &= miss == 0

    # 4. optional: the S002 model on packed test games reproduces the saved logits
    if args.model:
        import torch
        from network import GoRankResNet
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        net = GoRankResNet(num_classes=len(LEVELS))
        net.load_state_dict(torch.load(os.path.join(ROOT, 'tutorial', 'rank-trained-models', 'best_model.pth'),
                                       map_location='cpu'))
        net.eval().to(dev)
        ref = np.load(os.path.join(ROOT, 'logs', 'trials', 'rank-003-aggregation-rules', 'rank_logits_test.npz'))
        out = np.zeros((len(t), len(LEVELS)), np.float32)
        t0 = time.time()
        for s in range(0, len(t), 128):  # same batches as rank_logits.py (GPU_BATCH 128, file order)
            x = np.stack([render_tutorial(*te.game(t.start[i], t.n_moves[i])) for i in range(s, min(s + 128, len(t)))])
            with torch.no_grad():
                out[s:s + len(x)] = net(torch.from_numpy(x).float().to(dev)).float().cpu().numpy()
        order_ok = list(ref['qids']) == list(dict.fromkeys(t.question_id))
        diff = float(np.abs(out - ref['logits']).max())
        agree = float((out.argmax(1) == ref['logits'].argmax(1)).mean())
        print('model on packed test games vs rank-003 logits: question order same %s | max abs diff %.3g | '
              'argmax agreement %.4f | %.0f s' % (order_ok, diff, agree, time.time() - t0))
        ok &= order_ok and diff < 1e-3

    print('CHECK', 'PASS' if ok else 'FAIL')
    if not ok:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--nproc', type=int, default=5)
    sub.add_parser('audit')
    s = sub.add_parser('split')
    s.add_argument('--val-frac', type=float, default=0.10)
    s.add_argument('--min-per-level', type=int, default=40)
    c = sub.add_parser('check')
    c.add_argument('--n-train', type=int, default=2000)
    c.add_argument('--n-test', type=int, default=1000)
    c.add_argument('--seed', type=int, default=0)
    c.add_argument('--model', action='store_true')
    args = ap.parse_args()
    {'build': build, 'audit': audit, 'split': split, 'check': check}[args.cmd](args)


if __name__ == '__main__':
    main()
