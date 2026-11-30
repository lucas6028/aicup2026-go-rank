"""rank-031: embeddings from a train_sym.py encoder (label-free). Same outputs and options as sid/infer.py, plus --syms.

    python -X utf8 src/sid/infer_sym.py --run data/sid/<run> [--syms 1|8] [--sets ...] [--own-rows f.npy] [--opp-rows f.npy] [--update]

--syms 1  one pass in the recorded orientation (exactly sid/infer.py for this checkpoint)
--syms 8  the mean of the 8 embeddings (each board symmetry, feature map turned back to the recorded orientation), renormalised
With --own-rows / --opp-rows and --update only the listed training rows are rewritten in the existing file (e.g. the
query sides with 8 symmetries on top of a one-pass file).
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'cnn_v2'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import oppid  # noqa: E402
from train_sym import StyleNetSym, canon_perm  # noqa: E402


def load_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg'])
    model = StyleNetSym(cfg.pop('ncls'), **cfg)
    model.load_state_dict(ck['model'])
    return model.to(device).eval(), ck


@torch.no_grad()
def embed(model, packed, start, n_moves, colour, hd, device, out, out_rows, syms=1, batch=512, log=None):
    amp, cl = C.fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    N = len(start)
    order = np.argsort(n_moves, kind='stable')
    t0 = time.time()
    for bi, s0 in enumerate(range(0, N, batch)):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(start[idx], n_moves[idx])
        t = lambda a: torch.as_tensor(a, device=device)
        mv, cp, nn_, co, hh = t(mv), t(cp), t(n_moves[idx]), t(colour[idx]), t(hd[idx])
        e = 0
        for s in range(syms):
            x = render(mv, cp, nn_, co, torch.full((len(idx),), s, dtype=torch.long, device=device), hh)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                e = e + model.embed(x, canon_perm(render, s) if s else None).float()
        e = (F.normalize(e, dim=1) if syms > 1 else e).cpu().numpy().astype(np.float16)
        srt = np.argsort(out_rows[idx])
        out[out_rows[idx][srt]] = e[srt]
        if log and bi % 200 == 0:
            log('  %d / %d  (%.0f sides/s)' % (s0 + len(idx), N, (s0 + len(idx)) / max(time.time() - t0, 1e-9)))
    out.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--ckpt', default='best.pth')
    ap.add_argument('--syms', type=int, default=1, choices=(1, 8))
    ap.add_argument('--limit', type=int, default=0, help='smoke test: only the first N games of each set')
    ap.add_argument('--sets', default='train_own,train_opp,test_own,test_opp')
    ap.add_argument('--own-rows', default=None, help='npy of training gids: embed train_own only for these (others stay 0)')
    ap.add_argument('--opp-rows', default=None, help='npy of training gids: embed train_opp only for these (others stay 0)')
    ap.add_argument('--update', action='store_true', help='with --own-rows / --opp-rows: write these rows into the existing file')
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    device = torch.device('cuda')
    model, ck = load_model(os.path.join(a.run, a.ckpt), device)
    say = lambda m: print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
    say('checkpoint epoch %s step %s | symmetries averaged: %d' % (ck.get('epoch'), ck.get('step'), a.syms))
    g, _ = oppid.load_train()
    tg, _ = oppid.load_test()
    tabs = {'train': (g, C.Packed('train', os.path.join(ROOT, 'data'))), 'test': (tg, C.Packed('test', os.path.join(ROOT, 'data')))}
    for name in a.sets.split(','):
        kind, side = name.split('_')
        tab, packed = tabs[kind]
        if a.limit:
            tab = tab.iloc[:a.limit]
        full = len(tab)
        sub = np.arange(full)
        rows_file = {'train_own': a.own_rows, 'train_opp': a.opp_rows}.get(name)
        if rows_file:
            sub = np.unique(np.load(rows_file).astype(np.int64))
            tab = tab.iloc[sub]
        col = (tab['color'] == 'W').to_numpy().astype(np.int64)
        if side == 'opp':
            col = 1 - col
        hd = (tab['hd'] == 1).to_numpy().astype(np.int64)
        say('%s: %d sides' % (name, len(tab)))
        path = os.path.join(a.run, 'emb_%s%s%s.npy' % (name, '_limit' if a.limit else '', a.suffix))
        args = (model, packed, tab['start'].to_numpy(np.int64), tab['n_moves'].to_numpy(np.int64), col, hd, device)
        if a.update:
            assert rows_file and os.path.exists(path), '--update needs a row list and an existing file'
            out = np.lib.format.open_memmap(path, mode='r+')
            assert out.shape == (full, model.cfg['emb'])
            embed(*args, out, sub, syms=a.syms, log=say)
            del out
            continue
        out = np.lib.format.open_memmap(path + '.tmp', mode='w+', dtype=np.float16, shape=(full, model.cfg['emb']))
        embed(*args, out, sub, syms=a.syms, log=say)
        del out
        os.replace(path + '.tmp', path)
    say('done')


if __name__ == '__main__':
    main()
