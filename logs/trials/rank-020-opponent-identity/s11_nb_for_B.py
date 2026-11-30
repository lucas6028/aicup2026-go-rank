"""Step 11: direction B with the NB opening matcher instead of encoder prototypes.

Why: a prototype of 5-20 games of a player the encoder never trained on did not separate that player's sides
(s5 joint, epoch 1: B added 0.002). The NB matcher needs no training on a player: a profile is just the opening
counts of the question's games, so an unseen player is on the same footing as a gallery player (Task 1's NB
identifies players from 5-game questions).

For every pool-B side (the anonymous opponent's side of a gallery game) the two best question profiles of each
draw are kept, in the same format as the s4/s6 question files, so s5_evidence.py can use them unchanged
(option qfiles=nbq_sim). Label-free. Holdout is not touched.

    s11_nb_for_B.py            -> data/oppid/nbq_sim_q_{calib,dev}.npz (draws 0..R-1), nbq_simtest_q_test.npz
"""
import sys, os, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

OUT = os.path.join(oppid.DATA, 'oppid')
FINAL = len(sys.argv) > 1 and sys.argv[1] == 'FINAL'      # test submission only: pool B = every training game
HOLDOUT = len(sys.argv) > 1 and sys.argv[1] == 'HOLDOUT'  # the single final holdout run: holdout questions only
if HOLDOUT:
    assert os.environ.get('HOLDOUT_FINAL') == '1', 'set HOLDOUT_FINAL=1 for the single final holdout run'
K_OPEN, MU, R_NB = 12, 3.0, 8
t0 = time.time()
say = lambda *a: print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)

g, mv = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
tg, tmv = oppid.load_test()
first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
side_black_of = np.concatenate([is_b, (tg['color'] == 'B').to_numpy()])     # colour of the labelled / question side
poolB = np.arange(N) if FINAL else np.where(part == 'gallery')[0]

qsets = {}
cd = stacker.calib_draws(R=200, seed=0)
dd = ek.make_draws('dev', R=200)
for name, d in (() if FINAL else ((('holdout', ek.make_draws('holdout', R=200)),) if HOLDOUT else (('calib', cd), ('dev', dd)))):
    qsets[name] = dict(pid=d['pid'][:R_NB], label=d['label'][:R_NB], n=d['n'][:R_NB], gids=d['gids'][:d['goff'][R_NB]])
    assert (part[qsets[name]['gids']] == name).all()
q = tg.sort_values(['question_id', 'k'])
grp = q.groupby('question_id', sort=False)
qid = list(grp.groups.keys())
qsets_test = dict(pid=np.array([qid]), label=np.full((1, len(qid)), -1), n=np.array([[len(grp.get_group(x)) for x in qid]]),
                     gids=N + q['gid'].to_numpy(np.int64))
if not HOLDOUT:
    qsets['test'] = qsets_test

# one profile matrix for all sets: profile id = running index over (set, draw, question)
meta, off = {}, 0
for name, d in qsets.items():
    R, Q = d['n'].shape
    qcol = side_black_of[d['gids'][np.concatenate([[0], np.cumsum(d['n'].ravel())[:-1]])]].reshape(R, Q)
    meta[name] = dict(off=off, R=R, Q=Q, black=qcol, game_prof=off + np.repeat(np.arange(R * Q), d['n'].ravel()))
    off += R * Q
NPROF = off
out = {name: dict(qi=np.full((len(poolB), m['R'], 2), -1, np.int16), qv=np.full((len(poolB), m['R'], 2), -1e9, np.float32)) for name, m in meta.items()}
all_games = np.concatenate([d['gids'] for d in qsets.values()])
all_prof = np.concatenate([m['game_prof'] for m in meta.values()])
prof_black = np.concatenate([m['black'].ravel() for m in meta.values()])
say('profiles', NPROF, 'question games', len(all_games))

for black in (True, False):                                   # colour of the QUERY side = colour of the question
    T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
    keep = side_black_of[all_games] == black
    M = oppid.CondMatcher(T, all_games[keep], all_prof[keep], NPROF, mu=MU)
    say('tokens + profiles', 'B' if black else 'W', int(keep.sum()), 'games')
    sel = np.where(side_black_of[poolB] != black)[0]            # gallery games whose target has the other colour
    bad = ~prof_black if black else prof_black                  # profiles of the other colour have no games here
    for s in range(0, len(sel), 1000):
        ii = sel[s:s + 1000]
        S = M.scores(poolB[ii])
        S[:, bad] = -1e9
        for name, m in meta.items():
            blk = S[:, m['off']:m['off'] + m['R'] * m['Q']].reshape(len(ii), m['R'], m['Q'])
            part2 = np.argpartition(-blk, 1, axis=2)[:, :, :2]
            v = np.take_along_axis(blk, part2, 2)
            o = np.argsort(-v, axis=2)
            out[name]['qi'][ii] = np.take_along_axis(part2, o, 2)
            out[name]['qv'][ii] = np.take_along_axis(v, o, 2)
        if (s // 1000) % 50 == 0:
            say('  scored', s + len(ii), '/', len(sel))
    del M, T
for name, m in meta.items():
    o = out[name]
    o['qi'][o['qv'] < -1e8] = -1
    d = qsets[name]
    tag = 'nbq_final' if FINAL else ('nbq_simho' if name == 'holdout' else ('nbq_simtest' if name == 'test' else 'nbq_sim'))
    np.savez(os.path.join(OUT, f'{tag}_q_{name}.npz'), rows=poolB, qi=o['qi'], qv=o['qv'], pid=d['pid'], label=d['label'], n=d['n'], black=m['black'])
say('saved')
