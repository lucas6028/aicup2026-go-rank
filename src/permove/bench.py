"""rank-015 permove throughput: board rebuild alone, train step (fwd+bwd, fp16) and inference step per trunk size.
    python -X utf8 src/permove/bench.py [--games 20000] [--sizes 6x96,10x128,12x160] [--batch 512]
Uses a random subset of training games (no labels needed beyond the level; nothing is fitted or saved).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import Builder, NPLANES  # noqa: E402
from data import compact  # noqa: E402
from model import PerMoveNet  # noqa: E402
from train import Sampler  # noqa: E402


def timeit(fn, n, dev):
    for _ in range(3):
        fn()
    torch.cuda.synchronize(dev)
    t = time.time()
    for _ in range(n):
        fn()
    torch.cuda.synchronize(dev)
    return (time.time() - t) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument('--games', type=int, default=20000)
    ap.add_argument('--sizes', default='6x96,10x128,12x160')
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--steps', type=int, default=15)
    a = ap.parse_args()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    d = os.path.join(a.root, 'data')
    g = pd.read_csv(os.path.join(d, 'train_games.csv'), usecols=['n_moves', 'start', 'color'], nrows=200000)
    g = g.sample(a.games, random_state=0)
    moves = np.load(os.path.join(d, 'train_moves.npy'), mmap_mode='r')
    cap = np.load(os.path.join(d, 'train_cap.npy'), mmap_mode='r')
    mv, cp, st = compact(moves, cap, g.start.to_numpy(), g.n_moves.to_numpy())
    b = Builder(mv, cp, dev)
    colour = (g.color == 'W').to_numpy().astype(np.int64)
    s = Sampler(g.n_moves.to_numpy(), colour, np.zeros(len(g), np.int64), np.zeros(len(g), np.int64), st, dev, 0)
    print('gpu', torch.cuda.get_device_name(dev), '| torch', torch.__version__, '| batch', a.batch, flush=True)
    B = a.batch
    batch = s.sample(B)
    tb = timeit(lambda: b.build(batch[0], batch[1], batch[2], batch[3]), a.steps, dev)
    print('board rebuild only: %.1f ms / batch of %d = %.0f pos/s' % (tb * 1e3, B, B / tb), flush=True)
    best = {}
    for sz, amp, cl in [(z, m, c) for z in a.sizes.split(',') for m in (1, 0) for c in (0, 1)]:
        nb, ch = map(int, sz.split('x'))
        model = PerMoveNet(NPLANES, ch=ch, blocks=nb).to(dev)
        if cl:
            model = model.to(memory_format=torch.channels_last)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler('cuda', enabled=bool(amp))
        y = torch.randint(0, 10, (B,), device=dev)

        def step():
            x, label, legal = b.build(*s.sample(B)[:4])
            if cl:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=bool(amp)):
                lp, rl = model(x, label, legal)
            loss = -lp.gather(1, y[:, None]).mean() + F.cross_entropy(rl, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        torch.cuda.reset_peak_memory_stats(dev)
        tt = timeit(step, a.steps, dev)
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30
        model.eval()
        BI = 2 * B
        bi = s.sample(BI)

        @torch.no_grad()
        def inf():
            x, label, legal = b.build(bi[0], bi[1], bi[2])
            if cl:
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=bool(amp)):
                lp, rl, logp = model(x, label, legal, want_full=True)
            (-(logp.exp() * logp).sum(2)).sum().item()

        ti = timeit(inf, a.steps, dev)
        npar = sum(p.numel() for p in model.parameters()) / 1e6
        print('%-7s %s %s %.2fM params | train %.0f ms/step = %.0f pos/s (peak %.2f GiB) | inference %.0f pos/s'
              % (sz, 'fp16' if amp else 'fp32', 'NHWC' if cl else 'NCHW', npar, tt * 1e3, B / tt, peak, BI / ti),
              flush=True)
        best.setdefault(sz, {})[(amp, cl)] = (B / tt, BI / ti)
        del model, opt
        torch.cuda.empty_cache()
    for sz, v in best.items():
        (amp, cl), (tr, inf) = max(v.items(), key=lambda kv: kv[1][0])
        print('BEST_CONFIG %s amp %d channels_last %d train %.0f pos/s inference %.0f pos/s' % (sz, amp, cl, tr, inf),
              flush=True)


if __name__ == '__main__':
    main()
