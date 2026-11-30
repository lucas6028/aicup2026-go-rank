"""rank-015: coverage and sanity checks of the contract npz files (no labels used, nothing scored).
    python -X utf8 src/permove/check_outputs.py [--dir data/preds/permove] [--tag permove]
dev / holdout: every gid of the split's core and full pools (data/pools_v2.csv) is present.
test: exactly the 10,000 test gids. calib: every gid of data/humansl/calib_pool.csv (the canonical calib question
pool) and of the 400 calibration players' listed-colour HD<=1 games. All files: unique gids, finite logp [N,10],
n_moves equal to the number of own moves of each game.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import load_test_table, load_train_table, paths  # noqa: E402


def pool_gids(pl, split, col):
    s = pl.loc[pl.split == split, col]
    return set(int(x) for v in s if isinstance(v, str) and v for x in v.split(';'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument('--dir', default=None)
    ap.add_argument('--tag', default='permove')
    ap.add_argument('--opp', type=int, default=0, help='A5 opponent-move files: core pools + calib_pool, opp counts')
    a = ap.parse_args()
    P = paths(a.root)
    d = a.dir or os.path.join(P['data'], 'preds', 'permove')
    g = load_train_table(P['data'])
    t = load_test_table(P['data'])
    pl = pd.read_csv(os.path.join(P['data'], 'pools_v2.csv'), dtype={'player_id': str})
    cp = pd.read_csv(os.path.join(P['trial'], 'calib_players.csv'), dtype={'player_id': str})
    key = set(zip(cp.player_id, cp.colour))
    calib_all = set(g.gid[np.array([(p, c) in key for p, c in zip(g.player_id, g.color)]) & (g.hd.to_numpy() <= 1)])
    cpool = os.path.join(P['data'], 'humansl', 'calib_pool.csv')
    calib_canon = set(pd.read_csv(cpool).gid) if os.path.exists(cpool) else set()
    need = {'dev': pool_gids(pl, 'dev', 'core') | pool_gids(pl, 'dev', 'full'),
            'holdout': pool_gids(pl, 'holdout', 'core') | pool_gids(pl, 'holdout', 'full'),
            'test': set(t.gid), 'calib': calib_all | calib_canon}
    if a.opp:
        need = {'dev': pool_gids(pl, 'dev', 'core'), 'holdout': pool_gids(pl, 'holdout', 'core'),
                'test': set(t.gid), 'calib': calib_canon}
    own = {}
    n = g.n_moves.to_numpy()
    c = g.colour.to_numpy()
    if a.opp:
        c = 1 - c
        t = t.assign(colour=1 - t.colour)
    own['train'] = dict(zip(g.gid, (n - c + 1) // 2))
    own['test'] = dict(zip(t.gid, (t.n_moves.to_numpy() - t.colour.to_numpy() + 1) // 2))
    ok_all = True
    for s in ('dev', 'holdout', 'test', 'calib'):
        path = os.path.join(d, '%s_%s.npz' % (a.tag, s))
        if not os.path.exists(path):
            print('%-8s MISSING %s' % (s, path))
            ok_all = False
            continue
        z = np.load(path)
        gid = z['gid'].astype(np.int64)
        lp = z['logp']
        miss = need[s] - set(gid.tolist())
        om = own['test' if s == 'test' else 'train']
        nmv = z['n_moves']                                   # load once (indexing an NpzFile re-reads the array)
        nm_ok = all(int(nmv[i]) == om[int(x)] for i, x in enumerate(gid))
        ok = (len(np.unique(gid)) == len(gid) and lp.shape == (len(gid), 10) and np.isfinite(lp).all()
              and not miss and nm_ok and all(k in z.files for k in ('logp_gen', 'logp_disc', 'feat')))
        if s == 'test':
            ok = ok and set(gid.tolist()) == need['test']
        ok_all &= ok
        print('%-8s %s  %6d games  needed %6d  missing %d  n_moves=own moves: %s  finite: %s  -> %s' % (
            s, os.path.basename(path), len(gid), len(need[s]), len(miss), nm_ok, bool(np.isfinite(lp).all()),
            'OK' if ok else 'FAIL'))
    print('canonical calib pool (%s): %d gids' % (cpool, len(calib_canon)))
    print('ALL OK' if ok_all else 'SOME CHECKS FAILED')
    sys.exit(0 if ok_all else 1)


if __name__ == '__main__':
    main()
