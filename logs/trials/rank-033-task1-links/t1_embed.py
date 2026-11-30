"""rank-033: style embeddings (own and opponent side) of every game of the packed Task 1 test folder, with a
symmetry-trained all-players encoder. src/sid/infer_sym.py's load_model / embed, one pass (s = 0). Label-free.

    python -X utf8 logs/trials/rank-033-task1-links/t1_embed.py --run data/sid/sid_all_d20_sym [--data-dir data/t1test2]
writes <data-dir>/sid/<run name>/emb_test_{own,opp}.npy (float16 [N, 256], rows = gid of the folder's test_games.csv)."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'sid'))
import infer_sym as S  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data', 't1test2'))
a = ap.parse_args()
device = torch.device('cuda')
model, ck = S.load_model(os.path.join(a.run, 'best.pth'), device)
say = lambda m: print('[%s] %s' % (time.strftime('%H:%M:%S'), m), flush=True)
tab = pd.read_csv(os.path.join(a.data_dir, 'test_games.csv'), usecols=['gid', 'color', 'n_moves', 'start', 'hd'])
assert (tab['gid'].to_numpy() == np.arange(len(tab))).all()
packed = S.C.Packed('test', a.data_dir)
hd = (tab['hd'] == 1).to_numpy().astype(np.int64)
od = os.path.join(a.data_dir, 'sid', os.path.basename(os.path.normpath(a.run))); os.makedirs(od, exist_ok=True)
for side in ('own', 'opp'):
    path = os.path.join(od, 'emb_test_%s.npy' % side)
    if os.path.exists(path):
        say('%s exists; skipped' % path); continue
    col = (tab['color'] == 'W').to_numpy().astype(np.int64)
    if side == 'opp':
        col = 1 - col
    out = np.lib.format.open_memmap(path + '.tmp', mode='w+', dtype=np.float16, shape=(len(tab), model.cfg['emb']))
    S.embed(model, packed, tab['start'].to_numpy(np.int64), tab['n_moves'].to_numpy(np.int64), col, hd, device, out, np.arange(len(tab)), syms=1, log=say)
    del out; os.replace(path + '.tmp', path); say('wrote %s' % path)
