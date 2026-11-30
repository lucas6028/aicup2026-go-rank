"""Step 13: NB opening scores of every pool-B side (anonymous opponent of a gallery game) against the labelled
gallery profiles: the 30 best labelled candidates per side. Label-free.

Purpose: the "labelled competition" of direction B (is this side simply a labelled player?) and the pairing
lift rho currently rest on the encoder alone; with these scores they can use encoder + NB like direction A.
Profiles as in s9 (encoder classes, encoder training games only). The game's own target is masked.

    s13_nb_poolB.py <run dir>   -> data/oppid/nb_poolB_top.npz  (rows, idx [N,30] class index, val [N,30])
"""
import sys, os, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

RUN = sys.argv[1]
FINAL = len(sys.argv) > 2 and sys.argv[2] == 'FINAL'      # test submission only (all-players encoder run)
OUT = os.path.join(oppid.DATA, 'oppid')
K_OPEN, MU, TOP = 12, 3.0, 30
t0 = time.time()
say = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)
g, mv = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_of_pid = np.full(len(players), -1); cls_of_pid[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
train_gids = np.load(os.path.join(RUN, 'train_gids.npy'))
in_train = np.zeros(N, bool); in_train[train_gids] = True
first = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
tg, tmv = oppid.load_test()
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)      # same token universe as s9 / s11
poolB = np.arange(N) if FINAL else np.where(part == 'gallery')[0]
idx = np.zeros((len(poolB), TOP), np.int16); val = np.zeros((len(poolB), TOP), np.float16)
for black in (True, False):                                   # colour of the QUERY (opponent) side
    T = oppid.CondTokens([first, first_te], black, K=K_OPEN)
    rows = np.where(in_train & (is_b == black))[0]
    M = oppid.CondMatcher(T, rows, cls_of_pid[pid[rows]], len(classes), mu=MU)
    say('profiles', 'B' if black else 'W')
    sel = np.where(is_b[poolB] != black)[0]
    for s in range(0, len(sel), 1000):
        ii = sel[s:s + 1000]; r = poolB[ii]
        S = M.scores(r)
        c = cls_of_pid[pid[r]]; m = c >= 0
        S[np.arange(len(r))[m], c[m]] = -np.inf                # the opponent is not the target
        ti, tv = oppid.topk(S, TOP)
        idx[ii], val[ii] = ti, tv
        if (s // 1000) % 50 == 0:
            say('  scored', s + len(ii), '/', len(sel))
    del M, T
np.savez(os.path.join(OUT, ('nbF' if FINAL else 'nb') + '_poolB_top.npz'), rows=poolB, idx=idx, val=val)
say('saved')
