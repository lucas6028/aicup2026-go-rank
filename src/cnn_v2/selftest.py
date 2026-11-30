"""rank-013 cnn_v2 self-test (CPU by default; --cuda to run the renderer on the GPU).

1. The 8 symmetry permutations are distinct bijections, the identity is s=0, and they are closed under composition.
2. The GPU renderer equals an independent reference built from go_data.render_tutorial (cumsum-based, bit-exact
   with the official tutorial) for random training and test games, every symmetry, both target colours.
3. The model runs forward on a rendered batch.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
INV_TUT = C.go_data.TUT_INDEX[:C.NPT]          # point p -> flat index in the tutorial's board layout


def reference(moves, cap, colour, sym_perm, hd):
    """[CIN, 19, 19] uint8 built from render_tutorial's boards (states 0..n)."""
    n = len(moves)
    tut = C.go_data.render_tutorial(moves, cap, history=n + 1).reshape(n + 1, 2, C.NPT)   # [state, black/white, flat]
    boards = tut[:, :, INV_TUT]                                                            # back to p = y*19+x
    own_c, opp_c = (0, 1) if colour == 0 else (1, 0)
    states = [C.STRIDE * (j + 1) for j in range(C.KS)] + [n - C.STRIDE * (C.KE - 1 - k) for k in range(C.KE)]
    out = np.zeros((C.CIN, C.NPT), np.uint8)
    for s, t in enumerate(states):
        if 0 <= t <= n:
            out[2 * s, sym_perm[:C.NPT]] = boards[t, own_c]
            out[2 * s + 1, sym_perm[:C.NPT]] = boards[t, opp_c]
    last_by_target = ((n - 1) % 2) == colour
    out[2 * C.NSNAP] = 1
    out[2 * C.NSNAP + 1] = int(colour == 0)
    out[2 * C.NSNAP + 2] = int(not last_by_target)
    out[2 * C.NSNAP + 3] = int(hd == 1)
    return out.reshape(C.CIN, C.SIZE, C.SIZE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cuda', action='store_true')
    ap.add_argument('--games', type=int, default=48)
    a = ap.parse_args()
    dev = torch.device('cuda' if a.cuda else 'cpu')
    P = C.sym_perms()
    assert len({tuple(p) for p in P}) == 8, 'symmetries not distinct'
    assert all(sorted(p[:C.NPT]) == list(range(C.NPT)) and p[C.NPT] == C.NPT for p in P)
    assert (P[0] == np.arange(C.NPT + 1)).all()
    S = {tuple(p) for p in P}
    assert all(tuple(P[i][P[j]]) in S for i in range(8) for j in range(8)), 'not closed under composition'
    print('symmetries: 8 distinct bijections, identity, closed: OK')

    rng = np.random.default_rng(0)
    render = C.Renderer(dev)
    n_checked = 0
    for kind in ('train', 'test'):
        import pandas as pd
        tab = pd.read_csv(os.path.join(ROOT, 'data', '%s_games.csv' % kind), usecols=['gid', 'n_moves', 'start', 'color'])
        pk = C.Packed(kind, os.path.join(ROOT, 'data'))
        nm = tab.n_moves.to_numpy()
        pick = list(rng.choice(len(tab), a.games - 4, replace=False)) + [int(nm.argmin()), int(nm.argmax())]
        pick += list(np.flatnonzero(nm <= 128)[:2])      # start block runs past the end of the game
        pick = np.array(pick)
        st = tab.start.to_numpy(np.int64)[pick]
        n = nm.astype(np.int64)[pick]
        colour = rng.integers(0, 2, len(pick))
        sym = rng.integers(0, 8, len(pick))
        hd = rng.integers(0, 3, len(pick))
        mv, cp = pk.gather(st, n)
        x = render(torch.as_tensor(mv, device=dev), torch.as_tensor(cp, device=dev), torch.as_tensor(n, device=dev),
                   torch.as_tensor(colour, device=dev), torch.as_tensor(sym, device=dev),
                   torch.as_tensor(hd, device=dev)).float().cpu().numpy()
        assert x.shape == (len(pick), C.CIN, C.SIZE, C.SIZE)
        for b in range(len(pick)):
            m_, c_ = pk.moves[st[b]:st[b] + n[b]], pk.cap[st[b]:st[b] + n[b]]
            ref = reference(m_, c_, int(colour[b]), P[sym[b]], int(hd[b]))
            bad = np.flatnonzero((x[b] != ref).reshape(C.CIN, -1).any(1))
            assert bad.size == 0, '%s game row %d (n=%d, colour %d, sym %d): planes %s differ' % (
                kind, pick[b], n[b], colour[b], sym[b], bad[:10])
            n_checked += 1
        print('%s: %d games (n %d..%d, all syms/colours mixed) rendered == reference' % (kind, len(pick), n.min(), n.max()))
    model = C.RankNet(ch=32, blocks=2).to(dev)
    with torch.no_grad():
        y = model(torch.as_tensor(x[:4], device=dev))
    assert y.shape == (4, C.K)
    print('model forward OK; ALL %d renders match. SELFTEST PASS' % n_checked)


if __name__ == '__main__':
    main()
