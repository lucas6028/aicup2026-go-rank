"""rank-029: src/cnn_v2/infer.py's `test` branch for a packed test folder of any size (that script asserts 10,000 games).
Same model setup, same C.predict call (8 symmetries, batch 256), same output keys.

    python -X utf8 cnn_infer.py --ckpt data/preds/cnn_v2/run/best.pth --data-dir data/t1test2 --out F.npz [--limit N]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'cnn_v2'))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--data-dir', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit('%s exists; refusing to overwrite' % a.out)
device = torch.device('cuda')
ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
use_hd = bool(ck.get('use_hd'))
model = C.RankNet(**ck['cfg']).to(device)
if C.fast_settings(device)[1]:
    model = model.to(memory_format=torch.channels_last)
model.load_state_dict(ck['model'])
print('ckpt %s | epoch %s | use_hd %s | fast_settings %s' % (a.ckpt, ck.get('epoch'), use_hd, C.fast_settings(device)), flush=True)
t0 = time.time()
tab = C.load_test_table(a.data_dir, use_hd)
if a.limit:
    tab = tab.iloc[:a.limit].reset_index(drop=True)
packed = C.Packed('test', a.data_dir)
logp, lp0 = C.predict(model, packed, tab, device, syms=tuple(range(8)), batch=256, log_every=50)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
np.savez(a.out, gid=tab.gid.to_numpy(np.int64), logp=logp, n_moves=tab.n_moves.to_numpy(np.int64),
         label=tab.label.to_numpy(np.int64), logp_sym0=lp0)
print('test: %d games -> %s (%.1f min)' % (len(tab), a.out, (time.time() - t0) / 60), flush=True)
