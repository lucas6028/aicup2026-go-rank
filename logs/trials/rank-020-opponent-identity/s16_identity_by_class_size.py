"""Step 16 (identity only, no rank label): how well is a player recognised as a function of how many of his games
the encoder trained on?  Direction B has to recognise a question's player from 5-20 games, so the small classes
of the encoder show what "training on the question's games as a class" could reach, next to what the prototype /
NB-profile route reaches now.

Queries: own side of the encoder's held-out gallery games (lab_val from s6, nb_val from s9). Truth = the player.
    s16_identity_by_class_size.py <run dir> <prefix, e.g. nnwc_sim>
"""
import sys, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

RUN, REF = sys.argv[1], sys.argv[2]
OUT = os.path.join(oppid.DATA, 'oppid')
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_of_pid = np.full(len(players), -1); cls_of_pid[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
tr = np.load(os.path.join(RUN, 'train_gids.npy'))
is_b = (g['color'] == 'B').to_numpy()
n_all = np.bincount(pid[tr], minlength=len(players))
n_col = {True: np.bincount(pid[tr[is_b[tr]]], minlength=len(players)), False: np.bincount(pid[tr[~is_b[tr]]], minlength=len(players))}
lab = dict(np.load(os.path.join(OUT, f'{REF}_lab_val.npz'))); nb = np.load(os.path.join(OUT, 'nb_val.npz'))
rows, idx, nn = lab['rows'], lab['idx'], lab['val'].astype(np.float64)
truth = pid[rows]
nbs_full = nb['score']
enc_top1 = idx[:, 0] == truth
nb_top1 = nbs_full.argmax(1) == cls_of_pid[truth]
n_same = np.where(is_b[rows], n_col[True][truth], n_col[False][truth])        # training games of the true player in the query's colour
print(f'{len(rows)} held-out games; encoder top-1 {enc_top1.mean():.4f}, NB top-1 {nb_top1.mean():.4f} (among {len(classes)} classes)')
print('training games of the true player (all colours) | queries | encoder top-1 | truth in encoder top-50')
for lo, hi in ((5, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 400), (400, 5000)):
    m = (n_all[truth] >= lo) & (n_all[truth] < hi)
    if m.sum():
        print(f'   [{lo:4d}, {hi:4d})   {m.sum():6d}   {enc_top1[m].mean():.3f}   {(idx[m] == truth[m][:, None]).any(1).mean():.3f}')
print('training games of the true player in the QUERY colour | queries | NB top-1')
for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 5000)):
    m = (n_same >= lo) & (n_same < hi)
    if m.sum():
        print(f'   [{lo:4d}, {hi:4d})   {m.sum():6d}   {nb_top1[m].mean():.3f}')
