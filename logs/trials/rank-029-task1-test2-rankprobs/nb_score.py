"""rank-029: the NB opening scores of direction A for the opponent side of every game of a packed test folder.
This is rank-020 s9_nb_for_A.py in FINAL mode (data/sid/final1 profiles, set 'test' only) with the test table and
moves read from --data-dir instead of data/. Same K_OPEN, MU, CondTokens([train, test]) / CondMatcher calls.

    python -X utf8 nb_score.py --data-dir data/t1test2 --out data/t1test2/oppid/nb_test.npz
    python -X utf8 nb_score.py --data-dir data --out <scratch> --check data/oppid/nbF_test.npz --rows 1500   (regression)
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import oppid  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--data-dir', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--check', default='')
ap.add_argument('--rows', type=int, default=0, help='regression: score only every n-th test side (the vocabulary still uses all)')
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit('%s exists; refusing to overwrite' % a.out)
RUN = os.path.join(oppid.DATA, 'sid', 'final1')
K_OPEN, MU = 12, 3.0
t0 = time.time()
say = lambda *x: print(f'[{time.time() - t0:6.0f}s]', *x, flush=True)  # noqa: E731

g, mv = oppid.load_train()
N = len(g)
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
tg = pd.read_csv(os.path.join(a.data_dir, 'test_games.csv'), usecols=['gid', 'question_id', 'test_split', 'num_games', 'k', 'color', 'n_moves', 'start', 'hd'])
assert (tg['gid'].to_numpy() == np.arange(len(tg))).all()
tmv = np.load(os.path.join(a.data_dir, 'test_moves.npy'), mmap_mode='r')
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_pid = pd.Index(players).get_indexer(classes)
assert (cls_pid >= 0).all()
cls_of_pid = np.full(len(players), -1)
cls_of_pid[cls_pid] = np.arange(len(classes))
train_gids = np.load(os.path.join(RUN, 'train_gids.npy'))
first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
side_black_target = np.concatenate([is_b, (tg['color'] == 'B').to_numpy()])
r = N + tg['gid'].to_numpy(np.int64)
if a.rows:
    r = r[::a.rows]
out = np.zeros((len(r), len(classes)), np.float16)
in_train = np.zeros(N, bool)
in_train[train_gids] = True
for black in (True, False):                                       # colour of the QUERY (opponent) side
    T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
    rows = np.where(in_train & (is_b == black))[0]
    M = oppid.CondMatcher(T, rows, cls_of_pid[pid[rows]], len(classes), mu=MU)
    say('profiles', 'B' if black else 'W', len(rows), 'games')
    qb = ~side_black_target[r]
    sel = np.where(qb == black)[0]
    for s in range(0, len(sel), 1000):
        ii = sel[s:s + 1000]
        out[ii] = M.scores(r[ii]).astype(np.float16)
    say('scored test', 'B' if black else 'W', len(sel))
    del M, T
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, rows=r, score=out)
say('saved', a.out, out.shape)
if a.check:
    ref = np.load(a.check)
    pos = np.searchsorted(ref['rows'], r)
    assert (ref['rows'][pos] == r).all()
    d = np.abs(ref['score'][pos].astype(np.float32) - out.astype(np.float32))
    print('CHECK vs %s: %d rows, max |diff| %.3g, rows identical %.5f' % (a.check, len(r), d.max(), (d.max(1) == 0).mean()), flush=True)
