"""Step 9: opening-token (NB) match scores for direction A, to be combined with the style encoder's scores.

The NB matcher reads exact opening habits; the encoder reads the whole game. Their errors differ, so the sum of
the two scores should recognise more opponents than either. Label-free.

Profiles: the encoder's classes (gallery players), built from the encoder's TRAINING games only (its held-out
games are left out, so they can serve as identity queries with a known answer).
Query sets -> data/oppid/nb_<set>.npz  (rows, score float16 [n, n_classes] in the order of classes.txt):
    val     own side of the encoder's held-out gallery games (truth = the player; used to weight NB vs encoder)
    calib   opponent side of the calib-pool games        dev   opponent side of the dev core-pool games
    test    opponent side of the test games (rows = 1e6 + test gid)
    s9_nb_for_A.py <run dir> [sets, comma separated]
"""
import sys, os, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

RUN = sys.argv[1]
SETS = (sys.argv[2] if len(sys.argv) > 2 else 'val,calib,dev,test').split(',')
FINAL = len(sys.argv) > 3 and sys.argv[3] == 'FINAL'      # test submission only: the run is an all-players encoder
NBTAG = 'nbF' if FINAL else 'nb'
assert not FINAL or SETS == ['test'], 'FINAL mode scores the test set only (never calib / dev / holdout)'
OUT = os.path.join(oppid.DATA, 'oppid')
K_OPEN, MU = 12, 3.0
t0 = time.time()
say = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

g, mv = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
tg, tmv = oppid.load_test()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_pid = pd.Index(players).get_indexer(classes)
assert (cls_pid >= 0).all() and (FINAL or (part[np.isin(pid, cls_pid)] == 'gallery').all())
cls_of_pid = np.full(len(players), -1); cls_of_pid[cls_pid] = np.arange(len(classes))
train_gids = np.load(os.path.join(RUN, 'train_gids.npy'))
val_gids = np.load(os.path.join(RUN, 'val_gids.npy'))
assert FINAL or (part[train_gids] == 'gallery').all()
first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
side_black_target = np.concatenate([is_b, (tg['color'] == 'B').to_numpy()])     # colour of the labelled / question side

q = {}
if 'val' in SETS:
    q['val'] = (val_gids, True)                                   # (rows, query the target's own side)
if 'calib' in SETS:
    q['calib'] = (pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64), False)
if 'dev' in SETS:
    q['dev'] = (np.unique(ek.make_draws('dev', R=200)['gids']), False)
if 'test' in SETS:
    q['test'] = (N + tg['gid'].to_numpy(np.int64), False)
if 'holdout' in SETS:                                             # only for the single final holdout run
    assert os.environ.get('HOLDOUT_FINAL') == '1', 'set HOLDOUT_FINAL=1 for the single final holdout run'
    q['holdout'] = (np.unique(ek.make_draws('holdout', R=200)['gids']), False)
out = {k: np.zeros((len(r), len(classes)), np.float16) for k, (r, _) in q.items()}
in_train = np.zeros(N, bool); in_train[train_gids] = True
for black in (True, False):                                       # colour of the QUERY side
    T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
    rows = np.where(in_train & (is_b == black))[0]
    M = oppid.CondMatcher(T, rows, cls_of_pid[pid[rows]], len(classes), mu=MU)
    say('profiles', 'B' if black else 'W', len(rows), 'games')
    for k, (r, own) in q.items():
        qb = side_black_target[r] if own else ~side_black_target[r]
        sel = np.where(qb == black)[0]
        for s in range(0, len(sel), 1000):
            ii = sel[s:s + 1000]
            out[k][ii] = M.scores(r[ii]).astype(np.float16)
        say('scored', k, 'B' if black else 'W', len(sel))
    del M, T
for k, (r, _) in q.items():
    np.savez(os.path.join(OUT, f'{NBTAG}_{k}.npz'), rows=r, score=out[k])
if 'val' in q:
    r = q['val'][0]
    print('identity top-1 of NB alone on the held-out games: %.4f' % (out['val'].argmax(1) == cls_of_pid[pid[r]]).mean())
say('saved')
