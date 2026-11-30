"""rank-015 permove inference: per-game evidence from every own move (or a seeded subsample for the pilot).
    python -X utf8 src/permove/infer.py --ckpt RUN/model.pt --set dev --out data/preds/permove/feat_dev.npz

Sets: calib (the calibration players' question-colour games), dev / holdout (data/pools_v2.csv `full` pools, or
--pool core), test (all 10,000 test games, target colour = the question's colour), or a gid list file.
For each scored position (target to move): lp[10] = log P(played | level l), rl[10] = rank-head log-softmax,
ent[10] = entropy of each level head. Per game feat [F = 53], in this order:
    0..29   gen_ph{0,1,2}_l{0..9}: sum of lp over own moves with t < 50, 50 <= t < 150, t >= 150
    30..39  rank_l{0..9}:          sum of rl over all scored own moves
    40..49  ent_l{0..9}:           sum of ent over all scored own moves
    50..52  n_ph{0,1,2}:           number of scored own moves per phase
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import Builder, NPLANES  # noqa: E402
from data import LEVELS, calib_core, compact, load_test_table, load_train_table, own_positions, paths  # noqa: E402
from model import PerMoveNet  # noqa: E402

PHASES = (50, 150)
F_NAMES = (['gen_ph%d_%s' % (p, lv) for p in range(3) for lv in LEVELS] + ['rank_%s' % lv for lv in LEVELS]
           + ['ent_%s' % lv for lv in LEVELS] + ['n_ph%d' % p for p in range(3)])
NF = len(F_NAMES)


def set_gids(name, root, data_dir, trial_dir, pool, g):
    if name == 'calib':                     # pool 'full': all question-colour games; 'core': <= 30 per player
        if pool == 'core':
            return np.sort(np.concatenate(list(calib_core(g, trial_dir).values())))
        cp = pd.read_csv(os.path.join(trial_dir, 'calib_players.csv'), dtype={'player_id': str})
        key = set(zip(cp.player_id, cp.colour))
        m = np.array([(p, c) in key for p, c in zip(g.player_id, g.color)]) & (g.hd.to_numpy() <= 1)
        return g.gid.to_numpy()[m]
    if name in ('dev', 'holdout'):
        pl = pd.read_csv(os.path.join(data_dir, 'pools_v2.csv'), dtype={'player_id': str})
        pl = pl[pl.split == name]
        gids = np.unique(np.concatenate([np.array(s.split(';'), np.int64) for s in pl[pool]
                                         if isinstance(s, str) and s]))   # A1 can leave a pool empty (NaN)
        # pool games are the player's question colour: assert the table agrees
        col = dict(zip(pl.player_id, pl.colour))
        sub = g.iloc[gids]
        assert (sub.player_id.map(col) == sub.color).all(), 'pool colour mismatch'
        n2 = int((sub.hd.to_numpy() >= 2).sum())
        if n2:
            print('dropping %d HD>=2 pool games (amendment A1)' % n2, flush=True)
        return gids[sub.hd.to_numpy() <= 1]
    return np.loadtxt(name, dtype=np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--trial-dir', default=None)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--set', required=True)
    ap.add_argument('--pool', default='full')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--moves-per-game', type=int, default=0, help='>0: seeded subsample of own moves (pilot)')
    ap.add_argument('--use-hd', type=int, default=0)
    ap.add_argument('--hd-csv', default=None)
    ap.add_argument('--max-games', type=int, default=0)
    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--channels-last', type=int, default=0)
    ap.add_argument('--opponent', type=int, default=0,
                    help='1: score the moves of the NON-target colour (A5); planes are relative to the mover')
    a = ap.parse_args()
    P = paths(a.root)
    data_dir = a.data_dir or P['data']
    trial_dir = a.trial_dir or P['trial']
    if a.use_hd and not a.hd_csv:
        a.hd_csv = os.path.join(data_dir, 'train_hd.csv')
    dev = torch.device(a.device)
    torch.backends.cudnn.benchmark = True
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    model = PerMoveNet(**ck['cfg']).to(dev)
    if a.channels_last:
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ck['model'])
    model.eval()
    t0 = time.time()
    if a.set == 'test':
        g = load_test_table(data_dir)
        kind = 'test'
        gids = g.gid.to_numpy()
    else:
        g = load_train_table(data_dir, a.hd_csv if a.use_hd else None)
        kind = 'train'
        gids = set_gids(a.set, a.root, data_dir, trial_dir, a.pool, g)
    if a.max_games:
        gids = gids[:a.max_games]
    sub = g.iloc[gids] if kind == 'train' else g.set_index('gid').loc[gids].reset_index()
    if kind == 'test':
        assert (sub.gid.to_numpy() == gids).all()
    moves = np.load(os.path.join(data_dir, '%s_moves.npy' % kind), mmap_mode='r')
    cap = np.load(os.path.join(data_dir, '%s_cap.npy' % kind), mmap_mode='r')
    mv, cp, st = compact(moves, cap, sub.start.to_numpy(), sub.n_moves.to_numpy())
    b = Builder(mv, cp, dev)
    colour = sub.colour.to_numpy()
    if a.opponent:
        colour = 1 - colour                     # the mover is the opponent; 'own' planes = the opponent's stones
    hd = sub.hd.to_numpy().astype(np.int64) if a.use_hd else np.zeros(len(sub), np.int64)  # 0 unless trained with HD
    gi, t = own_positions(sub.n_moves.to_numpy(), colour)
    if a.moves_per_game:
        rng = np.random.default_rng(0)
        keep = np.zeros(len(t), bool)
        first = np.searchsorted(gi, np.arange(len(sub)))
        last = np.searchsorted(gi, np.arange(len(sub)), side='right')
        for j in range(len(sub)):
            n = last[j] - first[j]
            k = min(n, a.moves_per_game)
            keep[first[j] + rng.choice(n, k, replace=False)] = True
        gi, t = gi[keep], t[keep]
    log_every = max(1, (len(t) // a.batch) // 20)
    print('%s: %d games, %d positions, loaded in %.0f s' % (a.set, len(sub), len(t), time.time() - t0), flush=True)
    T = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
    feat = torch.zeros(len(sub), NF, dtype=torch.float64, device=dev)
    t1 = time.time()
    with torch.no_grad():
        for bi, i in enumerate(range(0, len(t), a.batch)):
            sl = slice(i, i + a.batch)
            gg = T(gi[sl])
            tt = T(t[sl])
            x, label, legal = b.build(T(st[gi[sl]]), tt, T(colour[gi[sl]]), None,
                                      T(hd[gi[sl]]) if a.use_hd else None)
            if a.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == 'cuda' and bool(a.amp)):
                lp, rl, logp = model(x, label, legal, want_full=True)
            rl = F.log_softmax(rl, 1)
            ent = -(logp.exp() * logp).sum(2)
            ph = (tt >= PHASES[0]).long() + (tt >= PHASES[1]).long()
            B = len(tt)
            rows = torch.zeros(B, NF, dtype=torch.float64, device=dev)
            cols = (ph[:, None] * 10 + torch.arange(10, device=dev)[None, :])
            rows.scatter_(1, cols, lp.double())
            rows[:, 30:40] = rl.double()
            rows[:, 40:50] = ent.double()
            rows.scatter_(1, (50 + ph)[:, None], 1.0)
            feat.index_add_(0, gg, rows)
            if bi % log_every == 0:
                done = i + B
                el = time.time() - t1
                print('  %d / %d positions, %.0f pos/s' % (done, len(t), done / max(el, 1e-6)), flush=True)
    feat = feat.cpu().numpy().astype(np.float32)
    el = time.time() - t1
    print('done: %d positions in %.0f s = %.0f pos/s' % (len(t), el, len(t) / max(el, 1e-6)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, gid=sub.gid.to_numpy().astype(np.int64), feat=feat,
                        n_scored=feat[:, 50:53].sum(1).astype(np.int64), feat_names=np.array(F_NAMES),
                        moves_per_game=np.int64(a.moves_per_game), ckpt=np.array(os.path.abspath(a.ckpt)),
                        opponent=np.int64(a.opponent))
    print('wrote', a.out)


if __name__ == '__main__':
    main()
