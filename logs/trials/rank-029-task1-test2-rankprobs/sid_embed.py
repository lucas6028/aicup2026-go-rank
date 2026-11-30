"""rank-029: src/sid/infer.py's test_opp embedding (the opponent side of every game of a packed test folder), written to
a NEW file instead of the run folder. Same load_model / embed calls, same colour and HD handling.

    python -X utf8 sid_embed.py --run data/sid/sid_all_d20 --data-dir data/t1test2 --out F.npy [--limit N]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'sid'))
import infer as sid_infer  # noqa: E402  (src/sid/infer.py: load_model, embed)

C = sid_infer.C
ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--ckpt', default='best.pth')
ap.add_argument('--data-dir', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--limit', type=int, default=0)
a = ap.parse_args()
if os.path.exists(a.out):
    sys.exit('%s exists; refusing to overwrite' % a.out)
device = torch.device('cuda')
model, ck = sid_infer.load_model(os.path.join(a.run, a.ckpt), device)
say = lambda m: print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)  # noqa: E731
say('%s: checkpoint epoch %s step %s | fast_settings %s' % (a.run, ck.get('epoch'), ck.get('step'), C.fast_settings(device)))
tab = pd.read_csv(os.path.join(a.data_dir, 'test_games.csv'), usecols=['gid', 'question_id', 'test_split', 'num_games', 'k', 'color', 'n_moves', 'start', 'hd'])
assert (tab['gid'].to_numpy() == np.arange(len(tab))).all()
if a.limit:
    tab = tab.iloc[:a.limit]
packed = C.Packed('test', a.data_dir)
col = 1 - (tab['color'] == 'W').to_numpy().astype(np.int64)          # the opponent's side
hd = (tab['hd'] == 1).to_numpy().astype(np.int64)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
out = np.lib.format.open_memmap(a.out + '.tmp', mode='w+', dtype=np.float16, shape=(len(tab), model.cfg['emb']))
sid_infer.embed(model, packed, tab['start'].to_numpy(np.int64), tab['n_moves'].to_numpy(np.int64), col, hd, device, out,
                np.arange(len(tab)), log=say)
del out
os.replace(a.out + '.tmp', a.out)
say('wrote %s (%d sides)' % (a.out, len(tab)))
