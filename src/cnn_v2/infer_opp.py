"""rank-032: the rank-013 CNN read from the OPPONENT's side (the level of the non-target player of each question game).

    python -X utf8 src/cnn_v2/infer_opp.py --ckpt data/preds/cnn_v2/run/best.pth --name cnn_v2_opp --out data/preds/cnn_v2

The model is unchanged (trained on target-side views of train_v2 games; calib, dev and holdout players held out). Here
every game is rendered with the colours swapped, so the network's "own" side is the opponent: the same thing rank-019's
permove_opp does with the per-move model. Games = exactly the gid lists of the existing opponent-view files
data/preds/permove/permove_pc_opp_{dev,holdout,calib,test}.npz (dev / holdout core pools, the calib pool, all test
games), so the stacker can use the output as a 'logp' source next to permove_opp.
Output per split: <out>/<name>_<split>.npz with gid int64 [N], logp float32 [N, 10] (mean log-softmax over the 8
symmetries, renormalised), logp_sym0, n_moves. No label is read or written. Label-free.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--splits', nargs='+', default=['dev', 'holdout', 'calib', 'test'])
    ap.add_argument('--gids-from', default=os.path.join(ROOT, 'data', 'preds', 'permove', 'permove_pc_opp_{split}.npz'))
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--hd-csv', default=os.path.join(ROOT, 'data', 'train_hd.csv'))
    a = ap.parse_args()
    assert a.name.endswith('_opp'), 'the output name must end in _opp'
    os.makedirs(a.out, exist_ok=True)
    device = torch.device('cuda')
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    use_hd = bool(ck.get('use_hd'))
    model = C.RankNet(**ck['cfg']).to(device)
    if C.fast_settings(device)[1]:
        model = model.to(memory_format=torch.channels_last)
    model.load_state_dict(ck['model'])
    print('ckpt %s | epoch %s | use_hd %s | OPPONENT view (colours swapped)' % (a.ckpt, ck.get('epoch'), use_hd), flush=True)
    trd = os.path.join(os.path.dirname(a.ckpt), 'train_gids.npy')
    train_gids = np.load(trd) if os.path.exists(trd) else None
    g = None
    for split in a.splits:
        t0 = time.time()
        path = os.path.join(a.out, '%s_%s.npz' % (a.name, split))
        if os.path.exists(path):
            raise SystemExit('REFUSED: %s exists' % path)
        gids = np.load(a.gids_from.format(split=split))['gid'].astype(np.int64)
        assert len(np.unique(gids)) == len(gids)
        if split == 'test':
            tab = C.load_test_table(a.data_dir, use_hd).set_index('gid').loc[gids].reset_index()
            packed = C.Packed('test', a.data_dir)
        else:
            if g is None:
                g = C.load_train_table(a.data_dir, a.data_dir, a.hd_csv)
                if not use_hd:
                    g['hd'] = 0
            tab = g.set_index('gid').loc[gids].reset_index()
            assert (tab['hd'] <= 1).all(), 'HD >= 2 games are not part of the opponent-view pools'
            if train_gids is not None:
                assert len(np.intersect1d(train_gids, gids)) == 0, 'a %s game was trained on' % split
            packed = C.Packed('train', a.data_dir)
        tab = tab.copy()
        tab['colour'] = 1 - tab['colour']                    # the network's own side = the opponent
        logp, lp0 = C.predict(model, packed, tab, device, syms=tuple(range(8)), batch=a.batch, log_every=50)
        np.savez(path, gid=gids, logp=logp, logp_sym0=lp0, n_moves=tab['n_moves'].to_numpy(np.int64))
        print('%s: %d opponent sides -> %s (%.1f min)' % (split, len(gids), path, (time.time() - t0) / 60), flush=True)


if __name__ == '__main__':
    main()
