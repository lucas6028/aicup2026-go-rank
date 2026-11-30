"""rank-016: verify training v1.1 differs from v1.0 only by HD[n], write data/train_hd.csv.

usage: python -I -X utf8 src/hd_v11.py verify
Streams the 10 level CSVs of v1.0 and v1.1 side by side (row-aligned).
"""
import csv, hashlib, os, re, sys, collections
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
AI = r'C:\Users\ttsh1\code\ai-cup\ai-cup-go\data'
V10 = os.path.join(AI, 'aicup2026-go-dataset', 'training')
V11 = os.path.join(AI, 'aicup2026-go-dataset-v1.1')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
STRICT11 = re.compile(r'\(;SZ\[19\]HD\[(\d+)\]((?:;[BW]\[(?:[a-s]{2})?\])*)\)\s*')
MOVE = re.compile(r';([BW])\[([a-t]{0,2})\]')


def find_dir():
    for dp, _, fs in os.walk(V11):
        if '_dl' in dp:
            continue
        if "train_D.csv" in fs:
            return dp
    raise SystemExit('train_D.csv not found in v1.1')


def pt(s):
    return 361 if s == '' else (ord(s[1]) - 97) * 19 + (ord(s[0]) - 97)


def verify():
    d11 = find_dir()
    print('v1.1 dir', d11)
    import pandas as pd
    gdf = pd.read_csv(os.path.join(DATA, 'train_games.csv'), usecols=['gid', 'level', 'row', 'player_id', 'game_id', 'color', 'n_moves'])
    g = gdf.to_dict('records')
    del gdf
    out = []  # (gid, hd)
    mism = collections.Counter()
    hd_by_level = collections.Counter()
    stones_check = collections.Counter()
    gi = 0
    csv.field_size_limit(10**9)
    for lv in LEVELS:
        f10 = csv.reader(open(os.path.join(V10, f'train_{lv}.csv'), encoding='utf8', newline=''))
        f11 = csv.reader(open(os.path.join(d11, f'train_{lv}.csv'), encoding='utf8', newline=''))
        h10, h11 = next(f10), next(f11)
        if h10 != h11:
            mism['header'] += 1
        n = 0
        for r10, r11 in zip(f10, f11):
            row = g[gi]
            n += 1
            if len(r10) != 5 or len(r11) != 5:
                mism['ncols'] += 1; gi += 1; out.append((row['gid'], -9)); continue
            if r10[0] != r11[0]: mism['player_id'] += 1
            if r10[1] != r11[1]: mism['game_id'] += 1
            if r10[2] != r11[2]: mism['rank'] += 1
            if r10[3] != r11[3]: mism['color'] += 1
            # alignment with train_games.csv
            if row['player_id'] != r11[0] or row['game_id'] != r11[1] or row['level'] != lv or int(row['row']) != n - 1 \
                    or row['color'] != r11[3]:
                mism['vs_train_games'] += 1
            s10, s11 = r10[4], r11[4]
            m = STRICT11.fullmatch(s11)
            if not m:
                mism['v11_format'] += 1
                out.append((row['gid'], -9)); gi += 1; continue
            hd = int(m.group(1))
            out.append((row['gid'], hd))
            hd_by_level[(lv, hd)] += 1
            stripped = s11.replace('HD[%s]' % m.group(1), '', 1)
            if stripped != s10:
                mism['sgf_after_strip'] += 1
            # moves vs v1.0 independently of the string compare
            if s11.count(';') - 1 != row['n_moves']: mism['n_moves'] += 1
            if 'AB[' in s11 or 'AW[' in s11: stones_check['AB/AW'] += 1
            # HD>=1: first move colour / pass anywhere
            if hd >= 1 and not m.group(2).startswith(';B['): mism['hd_first_not_B'] += 1
            gi += 1
        print(lv, 'rows', n, flush=True)
        if next(f10, None) is not None or next(f11, None) is not None:
            mism['row_count'] += 1
    print('total rows', gi, 'train_games rows', len(g))
    if gi != len(g): mism['total_rows'] += 1
    print('MISMATCHES', dict(mism), 'sum', sum(mism.values()))
    print('setup stones', dict(stones_check))
    with open(os.path.join(DATA, 'train_hd.csv'), 'w', encoding='utf8', newline='') as fh:
        fh.write('gid,hd\n')
        for gid, hd in out:
            fh.write(f'{gid},{hd}\n')
    print('HD counts per level:')
    for lv in LEVELS:
        print(lv, {h: hd_by_level[(lv, h)] for h in range(0, 10) if hd_by_level[(lv, h)]})


if __name__ == '__main__':
    verify()
