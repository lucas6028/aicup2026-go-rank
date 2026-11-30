"""Player-disjoint held-out question set for the rank task.

Every question comes from a different player (one question per eligible player), has
all games of one colour, and draws its game count from the empirical num_games
distribution of the 800 real test questions. Use it to cross-validate a calibrated
classifier on per-question features without player leakage. 'order' is a random
position within each level, so "first k per level" is a random subsample.

Games are stored as 'train_<LEVEL>:<0-based data-row>' references into tutorial/training.

Usage (from Task2_Project/):
    python -I -X utf8 src\\heldout_questions.py build [--seed 0] [--out CSV]
    python -I -X utf8 src\\heldout_questions.py check [--per-level 3]
In code: from heldout_questions import load_heldout
"""
import argparse
import glob
import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUT = os.path.join(ROOT, 'tutorial')
TEST_DIR = os.path.normpath(os.path.join(ROOT, '..', 'Go_Dataset', 'task2_tests'))
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
DEFAULT_CSV = os.path.join(ROOT, 'logs', 'trials', 'rank-007-heldout-questions',
                           'heldout_questions.csv')
MIN_GAMES = 20  # so any drawn n (5-20) is honoured without capping


def _train_files():
    fs = {os.path.splitext(os.path.basename(f))[0]: f
          for f in glob.glob(os.path.join(TUT, 'training', 'train_*.csv'))}
    return [(lv, fs['train_%s' % lv]) for lv in LEVELS]


def _small_columns():
    parts = []
    for lv, f in _train_files():
        d = pd.read_csv(f, usecols=['player_id', 'rank', 'color'])
        d['stem'] = 'train_%s' % lv
        d['row'] = np.arange(len(d), dtype=np.int64)
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def build(out, seed):
    t0 = time.time()
    df = _small_columns()
    print('rows', len(df), flush=True)

    lv_per_player = df.groupby('player_id')['rank'].nunique()
    multi = lv_per_player[lv_per_player > 1]
    assert len(multi) == 0, 'players in more than one level: %d' % len(multi)
    print('players', len(lv_per_player), 'each in exactly one level', flush=True)

    dist = np.concatenate([
        pd.read_csv(os.path.join(TEST_DIR, 'rank_prediction_test_%s.csv' % s),
                    usecols=['num_games'])['num_games'].to_numpy()
        for s in ('public', 'private')])
    print('test num_games: n=%d mean=%.3f min=%d max=%d' %
          (len(dist), dist.mean(), dist.min(), dist.max()), flush=True)

    rng = np.random.default_rng(seed)
    rows, capped = [], 0
    for li, lv in enumerate(LEVELS):
        d = df[df['rank'] == lv]
        groups = d.groupby(['player_id', 'color']).indices  # positional, deterministic
        by_player = {}
        for (p, c), idx in groups.items():
            if len(idx) >= MIN_GAMES:
                by_player.setdefault(p, {})[c] = idx
        players = sorted(by_player)
        stem = d['stem'].to_numpy()
        row = d['row'].to_numpy()
        for k, p in enumerate(rng.permutation(np.array(players, dtype=object))):
            cols = sorted(by_player[p])
            c = cols[int(rng.integers(len(cols)))]
            idx = by_player[p][c]
            n = int(dist[int(rng.integers(len(dist)))])
            if n > len(idx):
                n = len(idx)
                capped += 1
            pick = rng.choice(idx, n, replace=False)
            games = ';'.join('%s:%d' % (stem[i], row[i]) for i in pick)
            rows.append(('ho_%s_%04d' % (lv, k), lv, li, k, p, c, n, games))
        print('  %-3s eligible players %d' % (lv, len(players)), flush=True)

    assert capped == 0, 'capped draws: %d' % capped
    out_df = pd.DataFrame(rows, columns=['question_id', 'level', 'label', 'order',
                                         'player_id', 'color', 'n_games', 'games'])
    assert out_df['player_id'].is_unique, 'player_id appears in two questions'
    assert out_df['n_games'].between(5, 20).all(), 'n_games outside 5..20'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    out_df.to_csv(out, index=False, lineterminator='\n')
    print('questions per level', out_df['level'].value_counts().reindex(LEVELS).to_dict())
    print('mean n_games %.3f' % out_df['n_games'].mean())
    print('n capped below draw', capped)
    print('wrote', out, '%.0f s' % (time.time() - t0), flush=True)


def load_heldout(path=DEFAULT_CSV, per_level=None, levels=None):
    """Return (qids, labels, sgfs, colors, gq) like rank_logits.load_val plus colors.

    colors: one per game (the target player's side). gq: question index per game.
    """
    q = pd.read_csv(path, dtype={'player_id': str})
    if levels is not None:
        q = q[q['level'].isin(levels)]
    if per_level is not None:
        q = q[q['order'] < per_level]
    q = q.sort_values(['label', 'order'], kind='stable').reset_index(drop=True)

    refs = []  # (question index, stem, row)
    for qi, g in enumerate(q['games']):
        for s in g.split(';'):
            stem, r = s.rsplit(':', 1)
            refs.append((qi, stem, int(r)))
    sgf_of = {}
    for lv, f in _train_files():
        stem = 'train_%s' % lv
        need = sorted({r for _, s, r in refs if s == stem})
        if need:
            col = pd.read_csv(f, usecols=['sgf_content'])['sgf_content'].to_numpy()
            for r in need:
                sgf_of[(stem, r)] = col[r]
            del col
    sgfs = [sgf_of[(s, r)] for _, s, r in refs]
    gq = np.array([qi for qi, _, _ in refs], dtype=np.int64)
    qcol = q['color'].to_numpy()
    colors = qcol[gq] if len(gq) else np.array([], dtype=object)
    return q['question_id'].to_numpy(), q['label'].to_numpy(), sgfs, colors, gq


def check(path, per_level):
    qids, labels, sgfs, colors, gq = load_heldout(path, per_level=per_level)
    q = pd.read_csv(path, dtype={'player_id': str})
    q = q[q['order'] < per_level].sort_values(['label', 'order'], kind='stable')
    q = q.reset_index(drop=True)
    assert len(qids) == len(q) and len(sgfs) == len(gq) == len(colors)
    ok = True
    n_games = 0
    for lv, f in _train_files():
        stem = 'train_%s' % lv
        raw = pd.read_csv(f, usecols=['player_id', 'rank', 'color'], dtype={'player_id': str})
        for qi, g in enumerate(q['games']):
            for s in g.split(';'):
                st, r = s.rsplit(':', 1)
                if st != stem:
                    continue
                n_games += 1
                rr = raw.iloc[int(r)]
                if (rr['player_id'] != q.at[qi, 'player_id'] or rr['rank'] != q.at[qi, 'level']
                        or rr['color'] != q.at[qi, 'color']):
                    ok = False
                    print('MISMATCH', q.at[qi, 'question_id'], s, dict(rr), flush=True)
        del raw
    for qi in range(len(q)):
        m = gq == qi
        if m.sum() != q.at[qi, 'n_games'] or set(colors[m]) != {q.at[qi, 'color']}:
            ok = False
            print('SHAPE MISMATCH', q.at[qi, 'question_id'], flush=True)
    if not all(isinstance(s, str) and s.startswith('(') for s in sgfs):
        ok = False
        print('unexpected sgf content', flush=True)
    print('questions %d games %d' % (len(q), n_games))
    print('PASS' if ok else 'FAIL', flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--seed', type=int, default=0)
    b.add_argument('--out', default=DEFAULT_CSV)
    c = sub.add_parser('check')
    c.add_argument('--per-level', type=int, default=3)
    c.add_argument('--csv', default=DEFAULT_CSV)
    a = ap.parse_args()
    if a.cmd == 'build':
        build(a.out, a.seed)
    else:
        t0 = time.time()
        ok = check(a.csv, a.per_level)
        print('%.0f s' % (time.time() - t0))
        raise SystemExit(0 if ok else 1)


if __name__ == '__main__':
    main()
