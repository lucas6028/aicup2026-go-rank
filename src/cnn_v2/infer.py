"""rank-013 cnn_v2 inference -> per-game npz files (board contract: gid int64 [N], logp float32 [N,10]).

    python -X utf8 src/cnn_v2/infer.py --ckpt runs/cnn_v2/best.pth --out data/preds/cnn_v2 --splits dev holdout test
    python -X utf8 src/cnn_v2/infer.py --ckpt ... --out ... --splits dev --pool core --syms 1 --name pilot

- dev / holdout: every game in the pool (`full` = all same-colour games of the split's players, data/pools_v2.csv).
- test: all 10,000 games (data/test_games.csv), HD plane from its `hd` column if the model was trained with HD.
- calib: permove's 400 calibration players (train_v2, kept out of training via train.py --exclude-csv): all their
  games of the listed colour with HD <= 1; asserts no overlap with the run's train_gids.npy.
- logp = mean of log-softmax over the symmetries, renormalised (logsumexp); extra arrays: logp_sym0 (identity
  only), n_moves, label (-1 on test).
- Prints per-game accuracy / NLL / Spearman(expected level, n_moves) for dev only. Holdout is never scored here.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def pool_gids(meta_dir, split, pool):
    import pandas as pd
    p = pd.read_csv(os.path.join(meta_dir, 'pools_v2.csv'), dtype={'player_id': str})
    p = p[p.split == split]
    # after Amendment A1 some players' pools are empty (NaN in the csv)
    gids = np.concatenate([np.array(s.split(';'), np.int64) for s in p[pool] if isinstance(s, str) and s])
    assert len(np.unique(gids)) == len(gids)
    return np.sort(gids)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', default='cnn_v2')
    ap.add_argument('--splits', nargs='+', default=['dev', 'holdout', 'test'])
    ap.add_argument('--pool', default='full', choices=['full', 'core'])
    ap.add_argument('--syms', type=int, default=8, choices=[1, 8])
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--meta-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--hd-csv', default=None, help='needed for dev/holdout when the model uses the HD plane')
    ap.add_argument('--calib-csv', default=None, help="split 'calib': player_id,colour csv (permove's calibration "
                                                     'players); all their games of that colour with HD <= 1')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda')
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    use_hd = bool(ck.get('use_hd'))
    if use_hd and any(s != 'test' for s in a.splits):
        assert a.hd_csv, 'model was trained with the HD plane: pass --hd-csv'
    if 'calib' in a.splits:
        assert a.calib_csv and a.hd_csv, "split 'calib' needs --calib-csv and --hd-csv (HD <= 1 filter)"
    model = C.RankNet(**ck['cfg']).to(device)
    if C.fast_settings(device)[1]:
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ck['model'])
    print('ckpt %s | epoch %s step %s | ival %s | use_hd %s | syms %d' % (
        a.ckpt, ck.get('epoch'), ck.get('step'), {k: round(v, 4) for k, v in ck['ival'].items()
                                                  if isinstance(v, float)}, use_hd, a.syms), flush=True)
    syms = tuple(range(a.syms))
    g = None
    for split in a.splits:
        t0 = time.time()
        if split == 'test':
            tab = C.load_test_table(a.data_dir, use_hd)
            packed = C.Packed('test', a.data_dir)
            assert len(tab) == 10000
        else:
            if g is None:
                g = C.load_train_table(a.meta_dir, a.data_dir, a.hd_csv)
                if not use_hd:
                    g['hd_raw'] = g['hd']
                    g['hd'] = 0            # model trained without the HD plane
                else:
                    g['hd_raw'] = g['hd']
            if split == 'calib':
                import pandas as pd
                cp = pd.read_csv(a.calib_csv, dtype={'player_id': str})
                want = set(zip(cp.player_id, cp.colour))
                m = [(p, c) in want for p, c in zip(g.player_id, g.color)]
                tab = g[np.array(m) & (g.hd_raw <= 1)].reset_index(drop=True)
                assert (tab.split == 'train_v2').all() and tab.player_id.nunique() == len(cp)
                trd = os.path.join(os.path.dirname(a.ckpt), 'train_gids.npy')
                if os.path.exists(trd):
                    ov = np.intersect1d(np.load(trd), tab.gid.to_numpy())
                    print('CALIB GUARD: %d calib games, %d players; overlap with this model\'s training gids: %d' % (
                        len(tab), tab.player_id.nunique(), len(ov)), flush=True)
                    assert len(ov) == 0, 'calib games were trained on'
            else:
                gids = pool_gids(a.meta_dir, split, a.pool)
                tab = g.set_index('gid').loc[gids].reset_index()
                assert (tab.split == split).all()
            packed = C.Packed('train', a.data_dir)
        logp, lp0 = C.predict(model, packed, tab, device, syms=syms, batch=a.batch, log_every=50)
        out = {'gid': tab.gid.to_numpy(np.int64), 'logp': logp, 'n_moves': tab.n_moves.to_numpy(np.int64),
               'label': tab.label.to_numpy(np.int64)}
        if lp0 is not None and a.syms > 1:
            out['logp_sym0'] = lp0
        suffix = '' if a.pool == 'full' or split in ('test', 'calib') else '_' + a.pool
        path = os.path.join(a.out, '%s_%s%s.npz' % (a.name, split, suffix))
        np.savez(path, **out)
        msg = '%s: %d games -> %s (%.1f min)' % (split, len(tab), path, (time.time() - t0) / 60)
        if split == 'dev':
            m = C.game_metrics(logp, out['label'], out['n_moves'])
            msg += '\n  dev per-game (TTA %d): acc %.4f nll %.4f | Spearman(expected level, n_moves) %.3f vs label %.3f' % (
                a.syms, m['acc'], m['nll'], m['spearman_explevel_nmoves'], m['spearman_label_nmoves'])
            if 'logp_sym0' in out:
                m0 = C.game_metrics(lp0, out['label'])
                msg += '\n  dev per-game (identity only): acc %.4f nll %.4f' % (m0['acc'], m0['nll'])
        print(msg, flush=True)


if __name__ == '__main__':
    main()
