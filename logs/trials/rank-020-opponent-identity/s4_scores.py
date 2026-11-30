"""Step 4: all style-match scores needed for directions A and B (label-free; CPU; NB conditional matcher).

mode sim   : gallery = train_v2 minus calib (profiles from their own target-side games).
             Query sides: the opponent side of every gallery game (pool B), of the calib-pool games and of the
             dev core-pool games. Question profiles: gsim (400 gallery players set aside as pseudo-test),
             calib and dev draws 0..R-1.
mode final : gallery = all 8,007 training players; query sides: opponent side of every training game and of
             every test game; question profiles: the 800 test questions.

Outputs in data/oppid/<mode>_*.npz:
  lab_<set>.npz    rows, idx[N,M], val[N,M]   top-M labelled profiles for each query side (target masked)
  q_<split>.npz    rows (pool B), qi[N,R,2], qv[N,R,2]  best two question profiles of each draw, per query side;
                   pid[R,Q], label[R,Q], n[R,Q], colour[R,Q] of the questions (label = -1 for test)
Holdout is not touched.
"""
import sys, os, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

MODE = sys.argv[1] if len(sys.argv) > 1 else 'sim'
assert MODE in ('sim', 'simtest', 'final')
OUT = os.path.join(oppid.DATA, 'oppid'); os.makedirs(OUT, exist_ok=True)
K_OPEN, MU, TOPM, R_B = 12, 3.0, 12, 20
t0 = time.time()


def say(*a):
    print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


g, mv = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
is_b = (g['color'] == 'B').to_numpy()
pid, players = g['player_id'].factorize()
y = g['y'].to_numpy()
first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
tg, tmv = oppid.load_test()
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
te_is_b = (tg['color'] == 'B').to_numpy()
# side index convention: train game i -> i, test game j -> N + j

# ---------------------------------------------------------------- question sets
qsets = {}
if MODE == 'sim':
    gallery = part == 'gallery'
    # gsim: 400 gallery players (40 per level) set aside as pseudo-test, chosen like the calib players
    sim_players, qsets['gsim'] = oppid.gsim_draws(g, part, R=R_B)
    cd = stacker.calib_draws(R=200, seed=0)
    dd = ek.make_draws('dev', R=200)
    for name, d in (('calib', cd), ('dev', dd)):
        qsets[name] = dict(pid=d['pid'][:R_B], label=d['label'][:R_B], n=d['n'][:R_B], gids=d['gids'][:d['goff'][R_B]], goff=d['goff'][:R_B + 1])
    extra_query = {'calib': pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64),
                   'dev': np.unique(dd['gids'])}
    assert (part[extra_query['calib']] == 'calib').all() and (part[extra_query['dev']] == 'dev').all()
else:
    # 'final': every training player is in the gallery. 'simtest': the sim gallery, test questions only, so that
    # test match scores can be compared with calib / dev scores made with the very same gallery (transfer check).
    gallery = np.ones(N, bool) if MODE == 'final' else (part == 'gallery')
    q = tg.sort_values(['question_id', 'k'])
    grp = q.groupby('question_id', sort=False)
    qid = list(grp.groups.keys())
    qsets['test'] = dict(pid=np.array([qid]), label=np.full((1, len(qid)), -1), n=np.array([[len(grp.get_group(x)) for x in qid]]),
                         gids=N + q['gid'].to_numpy(np.int64), goff=np.array([0, len(q)]))
    extra_query = {'test': N + tg['gid'].to_numpy(np.int64)}

side_black_of = np.concatenate([is_b, te_is_b])          # colour of the TARGET side of every game (train then test)
pid_all = np.concatenate([pid, np.full(len(tg), -1)])

lab_out = {k: dict(rows=v, idx=np.zeros((len(v), TOPM), np.int32), val=np.zeros((len(v), TOPM), np.float32)) for k, v in extra_query.items()}
poolB = np.where(gallery)[0]
if MODE != 'simtest':                                      # simtest reuses sim_lab_poolB.npz
    lab_out['poolB'] = dict(rows=poolB, idx=np.zeros((len(poolB), TOPM), np.int32), val=np.zeros((len(poolB), TOPM), np.float32))
q_out = {}
for name, d in qsets.items():
    R, Q = d['n'].shape
    q_out[name] = dict(rows=poolB, qi=np.full((len(poolB), R, 2), -1, np.int16), qv=np.full((len(poolB), R, 2), -1e9, np.float32),
                       pid=d['pid'], label=d['label'], n=d['n'])

for black in (True, False):                               # colour of the QUERY side
    T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
    say('tokens', 'B' if black else 'W', 'V', T.V)
    # labelled profiles: gallery players' own games in which they hold this colour
    rows = np.where(gallery & (is_b == black))[0]
    M = oppid.CondMatcher(T, rows, pid[rows], len(players), mu=MU)
    ok = np.bincount(pid[rows], minlength=len(players)) >= 3
    for name, o in lab_out.items():
        sel = np.where(side_black_of[o['rows']] != black)[0]        # games whose target has the other colour
        for s in range(0, len(sel), 1000):
            ii = sel[s:s + 1000]; r = o['rows'][ii]
            S = M.scores(r)
            S[:, ~ok] = -np.inf
            tp = pid_all[r]; m = tp >= 0
            S[np.arange(len(r))[m], tp[m]] = -np.inf               # the opponent is not the target
            o['idx'][ii], o['val'][ii] = oppid.topk(S, TOPM)
        say('labelled pass', name, 'B' if black else 'W', len(sel))
    del M
    # question profiles of this colour, all draws in one matrix
    for name, d in qsets.items():
        R, Q = d['n'].shape
        gflat = d['gids']
        qcol = side_black_of[gflat[np.concatenate([[0], np.cumsum(d['n'].ravel())[:-1]])]].reshape(R, Q)   # colour of each question
        q_out[name]['black'] = q_out[name].get('black', qcol)
        qidx_of_game = np.repeat(np.arange(R * Q), d['n'].ravel())
        keep = side_black_of[gflat] == black
        prof = np.where(qcol.ravel() == black)[0]                   # question ids (r*Q+q) of this colour
        remap = np.full(R * Q, -1); remap[prof] = np.arange(len(prof))
        Mq = oppid.CondMatcher(T, gflat[keep], remap[qidx_of_game[keep]], len(prof), mu=MU)
        r_of, q_of = prof // Q, prof % Q
        bounds = np.searchsorted(r_of, np.arange(R + 1))
        o = q_out[name]
        sel = np.where(side_black_of[poolB] != black)[0]
        for s in range(0, len(sel), 1000):
            ii = sel[s:s + 1000]
            S = Mq.scores(poolB[ii])
            for r in range(R):
                a, b = bounds[r], bounds[r + 1]
                if b - a < 2:
                    continue
                ti, tv = oppid.topk(S[:, a:b], 2)
                o['qi'][ii, r] = q_of[a + ti]; o['qv'][ii, r] = tv
        del Mq
        say('question pass', name, 'B' if black else 'W', len(prof), 'profiles')
    del T

for name, o in lab_out.items():
    np.savez(os.path.join(OUT, f'{MODE}_lab_{name}.npz'), **o)
for name, o in q_out.items():
    np.savez(os.path.join(OUT, f'{MODE}_q_{name}.npz'), **o)
say('saved')
