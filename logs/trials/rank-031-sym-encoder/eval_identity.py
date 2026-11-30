"""rank-031: held-out identity (top-1, NLL) of an encoder under test-time views. Identity only (no rank label).

    eval_identity.py <run folder under data/sid> [--n 12000]

Views: the recorded game (s = 0); the 8 board symmetries (feature map turned back, train_sym.py); time crops (the game cut
at 100%, 85%, 70%, 55% of its moves, as the training crop does); both. The embedding of a side is the renormalised mean
over its views. Queries = the run's held-out own games (val_gids.npy), a seeded sample of --n.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
for p in ('src', 'src/cnn_v2', 'src/sid'):
    sys.path.insert(0, os.path.join(ROOT, p))
import common as C  # noqa: E402
import oppid  # noqa: E402
from infer_sym import load_model  # noqa: E402
from train import GpuPacked  # noqa: E402
from train_sym import canon_perm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('run')
ap.add_argument('--n', type=int, default=12000)
ap.add_argument('--batch', type=int, default=256)
a = ap.parse_args()
dev = torch.device('cuda')
run = os.path.join(ROOT, 'data', 'sid', a.run)
model, ck = load_model(os.path.join(run, 'best.pth'), dev)
names = open(os.path.join(run, 'classes.txt')).read().split()
g, _ = oppid.load_train()
vg = np.load(os.path.join(run, 'val_gids.npy'))
rng = np.random.default_rng(0)
vg = np.sort(rng.choice(vg, min(a.n, len(vg)), replace=False))
t = g.iloc[vg]
assert (t['gid'].to_numpy() == vg).all()
cls = {p: i for i, p in enumerate(names)}
y = torch.as_tensor(t['player_id'].map(cls).to_numpy(np.int64), device=dev)
st, nm, co, hd = (torch.as_tensor(x, device=dev) for x in (t['start'].to_numpy(np.int64), t['n_moves'].to_numpy(np.int64),
                                                               (t['color'] == 'W').to_numpy().astype(np.int64), (t['hd'] == 1).to_numpy().astype(np.int64)))
packed = GpuPacked(C.Packed('train', os.path.join(ROOT, 'data')), dev)
amp, cl = C.fast_settings(dev)
render = C.Renderer(dev, half=amp, channels_last=cl)
if cl:
    model = model.to(memory_format=torch.channels_last)
CROPS = (1.0, 0.85, 0.7, 0.55)
VIEWS = {'s = 0': [(0, 1.0)], '8 symmetries': [(s, 1.0) for s in range(8)], '4 time crops': [(0, c) for c in CROPS],
         '8 symmetries x 2 crops (100%, 70%)': [(s, c) for s in range(8) for c in (1.0, 0.7)]}
print('%s (epoch %s) | %d held-out own sides, %d classes' % (a.run, ck.get('epoch'), len(vg), len(names)))
order = torch.argsort(nm, stable=True)
with torch.no_grad():
    for name, views in VIEWS.items():
        hit = nll = 0.0
        for s0 in range(0, len(vg), a.batch):
            idx = order[s0:s0 + a.batch]
            e = 0
            for s, c in views:
                n_c = nm[idx] if c == 1.0 else torch.clamp((nm[idx].float() * c).long(), min=40).minimum(nm[idx])
                mv, cp = packed.gather(st[idx], n_c)
                x = render(mv, cp, n_c, co[idx], torch.full((len(idx),), s, dtype=torch.long, device=dev), hd[idx])
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    e = e + model.embed(x, canon_perm(render, s) if s else None).float()
            lg = model.logits(F.normalize(e, dim=1)).float()
            hit += (lg.argmax(1) == y[idx]).sum().item()
            nll += F.cross_entropy(lg, y[idx], reduction='sum').item()
        print('  %-36s top-1 %.4f  NLL %.4f' % (name, hit / len(vg), nll / len(vg)), flush=True)
