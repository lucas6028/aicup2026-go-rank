"""Second pass: player-weighted train reference vs test question means; board difference."""
import sys, json, pickle
import numpy as np, pandas as pd
sys.path.insert(0, '.')
import eda
tests_dir = sys.argv[1]
G, phase_lv, board_lv, metas = pickle.load(open('eda_stats.json.train.pkl', 'rb'))
G['hd'] = G['hd'].astype(int)
rows = []; tp = np.zeros(30, np.int64); tb = np.zeros(361, np.int64)
for split in ['public', 'private']:
    d = pd.read_csv(f'{tests_dir}/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
    for r in d.itertuples(index=False):
        rd = r._asdict()
        for k in range(1, int(r.num_games) + 1):
            rows.append([r.question_id, split, int(r.num_games), k] + eda.game_feats(rd[f'sgf_{k}'], rd[f'color_{k}'] == 'B', tp, tb))
T = pd.DataFrame(rows, columns=['question_id', 'split', 'num_games', 'k'] + eda.COLS)
T['hd'] = T['hd'].astype(int)
G1 = G[G.hd <= 1].copy()
for D in (G1, T):
    D['hd1'] = (D.hd == 1).astype(float)
    D['fk44'] = (D.first_kind == 0).astype(float); D['fk34'] = (D.first_kind == 1).astype(float)
    D['fk33'] = (D.first_kind == 2).astype(float); D['fkother'] = (D.first_kind == 3).astype(float)
F = eda.FEATS + ['hd1', 'fk44', 'fk34', 'fk33', 'fkother']
out = {}
# player x colour units with >=5 games (what a test question is: one player, one colour, HD<=1 games)
u = G1.groupby(['level', 'player_id', 'black'])[F].mean()
n = G1.groupby(['level', 'player_id', 'black']).size()
u = u[n >= 5].reset_index()
lv = u.groupby('level')[F].mean()
tq = T.groupby('question_id')[F].mean()
res = {}
for f in F:
    tm = float(tq[f].mean()); se = float(tq[f].std(ddof=1) / np.sqrt(len(tq)))
    lm = [float(v) for v in lv[f].values]
    res[f] = dict(test=tm, se=se, level_means=lm, lo=min(lm), hi=max(lm), bal=float(np.mean(lm)),
                  z_bal=(tm - float(np.mean(lm))) / se, outside=bool(tm < min(lm) or tm > max(lm)),
                  game_weighted=float(G1[f].mean()))
out['shift'] = res
out['units'] = int(len(u)); out['units_by_level'] = [int(v) for v in u.groupby('level').size().values]
# by colour for the two shifted features
bc = {}
for f in ['last_mover', 'early33', 'hd1', 'fk44', 'fk34', 'fk33']:
    bc[f] = dict(
        train_black=[float(v) for v in u[u.black == 1].groupby('level')[f].mean().values],
        train_white=[float(v) for v in u[u.black == 0].groupby('level')[f].mean().values],
        test_black=float(T[T.black == 1].groupby('question_id')[f].mean().mean()),
        test_white=float(T[T.black == 0].groupby('question_id')[f].mean().mean()))
out['by_colour'] = bc
# last mover by HD in test and train
out['last_by_hd'] = dict(test_hd0=float(T[T.hd == 0].last_mover.mean()), test_hd1=float(T[T.hd == 1].last_mover.mean()),
                         train_hd0=float(G1[G1.hd == 0].last_mover.mean()), train_hd1=float(G1[G1.hd == 1].last_mover.mean()),
                         train_hd1_black_last=float(G1[(G1.hd == 1) & (G1.black == 1)].last_mover.mean()),
                         train_hd1_white_last=float(G1[(G1.hd == 1) & (G1.black == 0)].last_mover.mean()),
                         train_hd0_black_last=float(G1[(G1.hd == 0) & (G1.black == 1)].last_mover.mean()),
                         train_hd0_white_last=float(G1[(G1.hd == 0) & (G1.black == 0)].last_mover.mean()),
                         test_black_last=float(T[T.black == 1].last_mover.mean()), test_white_last=float(T[T.black == 0].last_mover.mean()))
# early33 any-colour game level (either side plays 3-3 early) not available; skip.
# board: first own move location share (corner quadrant) & difference map
B = np.array(board_lv, float); B = B / B.sum(axis=1, keepdims=True)
diff = (B[9] - B[0])
top = np.argsort(-np.abs(diff))[:12]
out['board_top_diff'] = [[int(i % 19), int(i // 19), float(diff[i]), float(B[0][i]), float(B[9][i])] for i in top]
# fold to one octant-free quadrant view: fold x,y to 0..9
def fold(b):
    m = np.zeros((10, 10))
    for i, v in enumerate(b):
        x, y = i % 19, i // 19
        fx, fy = min(x, 18 - x), min(y, 18 - y)
        a, c = min(fx, fy), max(fx, fy)
        m[a, c] += v
    return m
out['fold_by_level'] = [fold(b).tolist() for b in B]
tbn = tb / tb.sum(); out['fold_test'] = fold(tbn).tolist()
# quadrant shares (asymmetry) for train-all and test
def quad(b):
    qd = np.zeros(4)
    for i, v in enumerate(b):
        x, y = i % 19, i // 19
        if x == 9 or y == 9: continue
        qd[(1 if x > 9 else 0) + (2 if y > 9 else 0)] += v
    return (qd / qd.sum()).tolist()
out['quad_train'] = quad(B.mean(axis=0)); out['quad_test'] = quad(tbn)
json.dump(out, open('eda_stats2.json', 'w'))
r = lambda v: round(v, 4)
for f, v in res.items():
    print(f"{f:14s} test {v['test']:.4f} ±{v['se']:.4f} | levels {v['lo']:.4f}..{v['hi']:.4f} bal {v['bal']:.4f} z {v['z_bal']:+.1f} outside={v['outside']} gw {v['game_weighted']:.4f}")
    print('     ', [round(x, 3) for x in v['level_means']])
print(out['units'], out['units_by_level'])
for f, v in bc.items(): print(f, 'TB', [round(x,3) for x in v['train_black']], 'TW', [round(x,3) for x in v['train_white']], 'test', r(v['test_black']), r(v['test_white']))
print({k: r(v) for k, v in out['last_by_hd'].items()})
print(out['board_top_diff']); print(out['quad_train'], out['quad_test'])
np.set_printoptions(precision=4, suppress=True, linewidth=200)
print(np.array(out['fold_by_level'][0])[:6,:10]); print(np.array(out['fold_by_level'][9])[:6,:10])
