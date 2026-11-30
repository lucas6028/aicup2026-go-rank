"""rank-015 check: GPU board reconstruction == go_data.render_tutorial (itself bit-exact with the official tutorial
parser, rank-010), plus symmetry consistency. Run from Task2_Project/:
    python -X utf8 src/permove/check_board.py --n 4000 [--device cpu]
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import go_data  # noqa: E402
from board import Builder, H, NL, NPLANES, NPT, sym_table  # noqa: E402
from data import load_train_table, own_positions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4000)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root = os.path.dirname(os.path.dirname(HERE))
    data_dir = os.path.join(root, 'data')
    g = load_train_table(data_dir)
    moves = np.load(os.path.join(data_dir, 'train_moves.npy'), mmap_mode='r')
    cap = np.load(os.path.join(data_dir, 'train_cap.npy'), mmap_mode='r')
    rng = np.random.default_rng(a.seed)
    # random games, plus the shortest/longest and games with many captures, so edge cases run
    pick = np.concatenate([rng.choice(len(g), a.n - 60, replace=False),
                           g.n_moves.nsmallest(20).index, g.n_moves.nlargest(20).index,
                           rng.choice(np.flatnonzero(g.n_moves.to_numpy() > 300), 20)])
    sub = g.iloc[pick].reset_index(drop=True)
    # keep only the selected games on the device
    from data import compact
    mv, cp, st = compact(moves, cap, sub.start.to_numpy(), sub.n_moves.to_numpy())
    b = Builder(mv, cp, a.device)
    gi_all, t_all = own_positions(sub.n_moves.to_numpy(), sub.colour.to_numpy())
    # one position per game: random own move, but force t in {colour, colour+2} (near 0) for 10% and last own move
    # for another 10%
    first = np.searchsorted(gi_all, np.arange(len(sub)))
    last = np.searchsorted(gi_all, np.arange(len(sub)), side='right') - 1
    sel = rng.integers(first, last + 1)
    m = rng.random(len(sub))
    sel = np.where(m < 0.1, first + (m < 0.05), np.where(m > 0.9, last, sel))
    sel = np.minimum(sel, last)
    gi, t = gi_all[sel], t_all[sel]
    dev = b.dev
    T = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
    colour = sub.colour.to_numpy()[gi]
    planes, label, legal = b.build(T(st[gi]), T(t), T(colour))
    planes = planes.cpu().numpy().reshape(len(gi), NPLANES, NPT)
    label = label.cpu().numpy()
    legal = legal.cpu().numpy()
    TI = go_data.TUT_INDEX[:NPT]
    bad = 0
    n_caps = 0
    for j in range(len(gi)):
        s0, tt, c = st[gi[j]], int(t[j]), int(colour[j])
        gm, gc = mv[s0:s0 + sub.n_moves[gi[j]]], cp[s0:s0 + sub.n_moves[gi[j]]]
        ref = go_data.render_tutorial(gm[:tt], gc[:tt], history=H).reshape(2 * H, 361)[:, TI]  # [2H, pt]
        n_caps += int((gc[:tt] < tt).sum())
        exp = np.zeros((NPLANES, NPT), np.float32)
        for h in range(H):
            r = H - 1 - h
            exp[2 * h] = ref[2 * r + c]
            exp[2 * h + 1] = ref[2 * r + 1 - c]
        for k in range(1, NL + 1):
            if tt - k >= 0:
                exp[2 * H + k - 1, gm[tt - k]] = 1
        exp[2 * H + NL] = 1
        exp[2 * H + NL + 1] = c
        exp[2 * H + NL + 2] = tt / 300.0
        ok = np.allclose(planes[j], exp, atol=1e-6) and label[j] == gm[tt] and \
            (legal[j] == ((exp[0] + exp[1]) == 0)).all() and legal[j][label[j]]
        bad += not ok
    print('identity: %d positions, %d games, mismatches %d; stones removed before t in sample: %d; t range %d..%d'
          % (len(gi), len(sub), bad, n_caps, t.min(), t.max()))
    assert bad == 0
    # symmetry: build with sym k, map back with the inverse permutation, compare with identity
    perm = sym_table()[:, :NPT]
    sbad = 0
    for k in range(8):
        pk, lk, gk = b.build(T(st[gi]), T(t), T(colour), sym=T(np.full(len(gi), k)))
        pk = pk.cpu().numpy().reshape(len(gi), NPLANES, NPT)
        back = pk[:, :, perm[k]]            # back[..., p] = pk[..., perm[k, p]]
        sbad += int(not np.allclose(back, planes)) + int((lk.cpu().numpy() != perm[k][label]).any()) \
            + int((gk.cpu().numpy()[:, perm[k]] != legal).any())
    print('symmetry: 8 transforms, inconsistencies %d' % sbad)
    assert sbad == 0
    print('label always legal: %s' % bool(legal[np.arange(len(gi)), label].all()))
    print('PASS')


if __name__ == '__main__':
    main()
