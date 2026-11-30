"""rank-013: check the cnn_v2 npz files against the board contract, and print dev-only per-game diagnostics.

    python -X utf8 logs/trials/rank-013-cnn-v2/check_outputs.py [--dir data/preds/cnn_v2] [--run <kernel run dir>]

- every file: unique int64 gid, finite float32 logp [N,10] whose rows are normalised (logsumexp = 0)
- dev / holdout: gids == the `full` pool of data/pools_v2.csv (which contains `core`), no HD>=2 gid
- test: gids == the 10,000 gids of data/test_games.csv
- calib: the listed colour of each of the 400 players in calib_players.csv, HD<=1, and no gid in the run's
  train_gids.npy (if --run is given)
- dev only: per-game accuracy / NLL, per level, Spearman(expected level, n_moves); writes cnn_v2_sym0_dev.npz
  (identity-only logp) for the pre-planned TTA comparison. Holdout: coverage only, never scored.
- calib: the per-game temperature that minimises NLL (information only; the npz files keep T = 1)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(ROOT, 'src', 'cnn_v2'))
from infer import pool_gids  # noqa: E402
import common as C  # noqa: E402

DATA = os.path.join(ROOT, 'data')


def basic(name, z):
    gid, logp = z['gid'], z['logp']
    assert gid.dtype == np.int64 and logp.dtype == np.float32 and logp.shape == (len(gid), 10), name
    assert len(np.unique(gid)) == len(gid), name + ': duplicate gid'
    assert np.isfinite(logp).all(), name + ': non-finite logp'
    lse = np.logaddexp.reduce(logp.astype(np.float64), axis=1)
    assert np.abs(lse).max() < 1e-4, name + ': rows not normalised (max |lse| %.2e)' % np.abs(lse).max()
    print('%-22s N=%6d  arrays %s  OK' % (name, len(gid), sorted(z.files)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default=os.path.join(DATA, 'preds', 'cnn_v2'))
    ap.add_argument('--run', default=None)
    ap.add_argument('--prefix', default='cnn_v2', help='file prefix (run 2: cnn_v2b)')
    a = ap.parse_args()
    P = a.prefix
    hd = pd.read_csv(os.path.join(DATA, 'train_hd.csv')).set_index('gid').hd
    g = C.load_train_table(DATA, DATA, os.path.join(DATA, 'train_hd.csv')).set_index('gid')
    for split in ('dev', 'holdout'):
        z = np.load(os.path.join(a.dir, '%s_%s.npz' % (P, split)))
        basic('%s_%s.npz' % (P, split), z)
        full, core = set(pool_gids(DATA, split, 'full')), set(pool_gids(DATA, split, 'core'))
        got = set(z['gid'].tolist())
        assert got == full and core <= got, '%s: gids != full pool (missing %d, extra %d)' % (
            split, len(full - got), len(got - full))
        assert (hd.loc[z['gid']] <= 1).all() and (g.loc[z['gid'], 'split'] == split).all()
        print('  %s: == full pool (%d gids, core %d inside), all HD<=1, all %s players' % (
            split, len(full), len(core), split))
        # evalkit's own question draws (gid coverage only; nothing is scored here, holdout never)
        sys.path.insert(0, os.path.join(ROOT, 'src'))
        import evalkit as ek
        for pool in ('core', 'full'):
            for fixed_n in (None, 5, 10, 15, 20):
                d = ek.make_draws(split, pool=pool, fixed_n=fixed_n)
                need = np.unique(d['gids'])
                assert np.isin(need, z['gid']).all(), '%s %s n=%s: draw gids missing' % (split, pool, fixed_n)
        print('  %s: covers every gid of evalkit draws (core + full, standard and n=5/10/15/20)' % split)
        import hashlib
        with open(os.path.join(a.dir, '%s_%s.npz' % (P, split)), 'rb') as f:
            print('  sha256 %s' % hashlib.sha256(f.read()).hexdigest())
    z = np.load(os.path.join(a.dir, P + '_test.npz'))
    basic(P + '_test.npz', z)
    t = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['gid'])
    assert set(z['gid'].tolist()) == set(t.gid) and len(t) == 10000
    print('  test: == the 10,000 test gids')
    cpath = os.path.join(a.dir, P + '_calib.npz')
    if os.path.exists(cpath):
        z = np.load(cpath)
        basic(P + '_calib.npz', z)
        cp = pd.read_csv(os.path.join(ROOT, 'logs', 'trials', 'rank-015-permove', 'calib_players.csv'),
                         dtype={'player_id': str})
        sub = g.loc[z['gid']]
        want = set(zip(cp.player_id, cp.colour))
        assert all((p, c) in want for p, c in zip(sub.player_id, sub.color)) and sub.player_id.nunique() == 400
        exp = g[np.array([(p, c) in want for p, c in zip(g.player_id, g.color)]) & (g.hd <= 1).to_numpy()]
        assert set(exp.index) == set(z['gid'].tolist()), 'calib gids != all listed-colour HD<=1 games'
        msg = '  calib: 400 players, listed colour only, HD<=1, complete'
        if a.run and os.path.exists(os.path.join(a.run, 'train_gids.npy')):
            ov = np.intersect1d(np.load(os.path.join(a.run, 'train_gids.npy')), z['gid'])
            assert len(ov) == 0
            msg += '; overlap with train_gids.npy: 0'
        canon = pd.read_csv(os.path.join(DATA, 'humansl', 'calib_pool.csv'), usecols=['gid']).gid.to_numpy(np.int64)
        miss = np.setdiff1d(canon, z['gid'])
        assert len(miss) == 0, 'canonical calib_pool gids missing: %d' % len(miss)
        msg += '; contains canonical calib_pool.csv (%d of %d gids)' % (len(canon), len(canon))
        print(msg)
        lp, lab = z['logp'].astype(np.float64), z['label']
        Ts = np.linspace(0.5, 2.0, 151)
        nll = [(-(lp / T - np.logaddexp.reduce(lp / T, axis=1, keepdims=True))[np.arange(len(lab)), lab]).mean()
               for T in Ts]
        print('  calib per-game: acc %.4f nll(T=1) %.4f | NLL-optimal temperature T=%.2f (nll %.4f) [info only]' % (
            (lp.argmax(1) == lab).mean(), nll[50], Ts[int(np.argmin(nll))], min(nll)))
    # dev-only diagnostics
    z = np.load(os.path.join(a.dir, P + '_dev.npz'))
    lab = z['label']
    m = C.game_metrics(z['logp'], lab, z['n_moves'])
    m0 = C.game_metrics(z['logp_sym0'], lab)
    print('dev per-game (8-sym TTA): acc %.4f nll %.4f | identity only: acc %.4f nll %.4f' % (
        m['acc'], m['nll'], m0['acc'], m0['nll']))
    print('dev Spearman(expected level, n_moves) %.3f vs label %.3f' % (
        m['spearman_explevel_nmoves'], m['spearman_label_nmoves']))
    pred = z['logp'].argmax(1)
    print('dev per-level per-game acc: ' + '  '.join('%s %.3f' % (lv, (pred[lab == i] == i).mean())
                                                      for i, lv in enumerate(C.LEVELS)))
    print('dev predicted-level share:  ' + '  '.join('%s %.3f' % (lv, (pred == i).mean())
                                                      for i, lv in enumerate(C.LEVELS)))
    out = os.path.join(a.dir, P + '_sym0_dev.npz')
    np.savez(out, gid=z['gid'], logp=z['logp_sym0'])
    print('wrote', out)


if __name__ == '__main__':
    main()
