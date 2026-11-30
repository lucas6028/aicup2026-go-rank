"""rank-029 step 1: pack the Task 1 "test2" games (new test set, 1-10 games per unit, both colours) in the Task 2
packed format, as a SEPARATE 'test' split in its own folder. Nothing under data/ outside OUT is written.

    python -I -X utf8 logs/trials/rank-029-task1-test2-rankprobs/pack.py [--regress]

Units (one row group per unit, k = 1..n_games, `question_id` = the unit id copied verbatim):
    candidate  player_id of candidates2_{public,private}.csv  10 games, file order
    question   question_id of test2_{public,private}.csv      num_games games, sgf_1.. order
Writes OUT/test_moves.npy, test_cap.npy, test_games.csv (columns exactly as src/preprocess.py build writes them for
the Task 2 test set; test_split = pub2 / priv2) and OUT/units.csv (set, kind, id, n_games, first gid),
OUT/game_map.csv (gid, set, kind, id, k, game_id or '').
--regress: rebuild the Task 2 test split with the same row/concat code into a scratch folder and require byte-equal
test_moves.npy / test_cap.npy / test_games.csv against data/.
"""
import argparse
import array
import filecmp
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import preprocess as pp  # noqa: E402
from go_data import parse_game  # noqa: E402

T1 = os.path.normpath(os.path.join(ROOT, '..', 'Go_Dataset', 'task1_tests'))
OUT = os.path.join(ROOT, 'data', 't1test2')
SETS = (('pub2', 'public'), ('priv2', 'private'))


def rows_task1():
    rows, pts, caps, gmap, units = [], array.array('h'), array.array('h'), [], []

    def add(uid, tsplit, ng, k, colour, sgf, kind, game_id):
        g = parse_game(sgf)
        pts.extend(g['pts'])
        caps.extend(g['cap'])
        rows.append([uid, tsplit, ng, k, colour] + pp._parse_row(g))
        gmap.append([tsplit, kind, uid, k, game_id])

    for tag, sp in SETS:
        c = pd.read_csv(os.path.join(T1, 'player_identification_candidates2_%s.csv' % sp), dtype=str, keep_default_na=False)
        assert c.player_id.str.startswith(tag + '_p_').all() and c.color.isin(['B', 'W']).all()
        for pid, grp in c.groupby('player_id', sort=False):          # file order of first appearance; games in file order
            assert len(grp) == 10
            units.append([tag, 'candidate', pid, len(grp)])
            for k, (_, r) in enumerate(grp.iterrows(), 1):
                add(pid, tag, len(grp), k, r['color'], r['sgf_content'].strip(), 'candidate', r['game_id'])
        q = pd.read_csv(os.path.join(T1, 'player_identification_test2_%s.csv' % sp), dtype=str, keep_default_na=False)
        assert q.question_id.str.startswith(tag + '_q_').all() and q.question_id.is_unique
        for _, r in q.iterrows():
            ng = int(r['num_games'])
            assert ng in (1, 2, 3, 5)
            units.append([tag, 'question', r['question_id'], ng])
            for k in range(1, 21):
                col = 'sgf_%d' % k
                if col not in r.index:
                    break
                s = r[col].strip()
                if k > ng:
                    assert s == '' and r['color_%d' % k].strip() == '', (r['question_id'], k)
                    continue
                assert r['color_%d' % k] in ('B', 'W')
                add(r['question_id'], tag, ng, k, r['color_%d' % k], s, 'question', '')
    return rows, pts, caps, gmap, units


def rows_task2():
    """src/preprocess.py build, test part, line for line (the regression reference)."""
    rows, pts, caps = [], array.array('h'), array.array('h')
    for tsplit in ('public', 'private'):
        d = pd.read_csv(os.path.join(pp.TEST_DIR, 'rank_prediction_test_%s.csv' % tsplit), dtype=str, keep_default_na=False)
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
                rows.append([r['question_id'], tsplit, ng, k, r['color_%d' % k]] + pp._parse_row(g))
    return rows, pts, caps


def write(rows, pts, caps, out):
    os.makedirs(out, exist_ok=True)
    tg = pd.DataFrame(rows, columns=['question_id', 'test_split', 'num_games', 'k', 'color'] + pp.PARSE_COLS)
    tg, total = pp._concat('test', [(tg, np.frombuffer(pts, np.int16), np.frombuffer(caps, np.int16))], out)
    return tg, total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--regress', action='store_true')
    a = ap.parse_args()
    if a.regress:
        tmp = tempfile.mkdtemp(prefix='r029_pack_')
        write(*rows_task2(), tmp)
        for f in ('test_moves.npy', 'test_cap.npy', 'test_games.csv'):
            same = filecmp.cmp(os.path.join(tmp, f), os.path.join(pp.DATA, f), shallow=False)
            print('REGRESS %s byte-equal to data/%s: %s' % (f, f, same), flush=True)
            assert same
        for f in os.listdir(tmp):
            os.remove(os.path.join(tmp, f))
        os.rmdir(tmp)
    if os.path.exists(os.path.join(OUT, 'test_games.csv')):
        sys.exit('%s already holds a packed set; refusing to overwrite' % OUT)
    rows, pts, caps, gmap, units = rows_task1()
    tg, total = write(rows, pts, caps, OUT)
    gm = pd.DataFrame(gmap, columns=['set', 'kind', 'id', 'k', 'game_id'])
    gm.insert(0, 'gid', tg['gid'].to_numpy())
    gm.to_csv(os.path.join(OUT, 'game_map.csv'), index=False, lineterminator='\n')
    un = pd.DataFrame(units, columns=['set', 'kind', 'id', 'n_games'])
    un.to_csv(os.path.join(OUT, 'units.csv'), index=False, lineterminator='\n')
    bad = tg[(tg['strict'] == 0) | (tg['black_first'] == 0) | (tg['alternating'] == 0) | (tg['illegal'] != '')]
    print('packed %d units (%s), %d games, %d moves -> %s' % (len(un), un.groupby(['set', 'kind']).size().to_dict(), len(tg), total, OUT))
    print('games outside the official format / not black-first alternating / illegal: %d' % len(bad))
    print('HD values %s | colours %s | n_moves min %d max %d' % (tg.hd.value_counts().to_dict(), tg.color.value_counts().to_dict(),
                                                              tg.n_moves.min(), tg.n_moves.max()))
    print('units per n_games:', un.groupby(['kind', 'n_games']).size().to_dict())
    assert len(bad) == 0 and tg.hd.isin([0, 1]).all() and tg.question_id.nunique() == len(un) == 2000


if __name__ == '__main__':
    main()
