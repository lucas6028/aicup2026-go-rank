"""rank-013 cnn_v2 speed probe: time the CPU gather, the GPU render and one training step separately.

    python -X utf8 src/cnn_v2/bench.py [--batch 256] [--steps 30] [--ch 256 --blocks 10]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--ch', type=int, default=256)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'))
    ap.add_argument('--no-cl', action='store_true', help='NCHW instead of channels_last')
    ap.add_argument('--fp32', action='store_true', help='no autocast')
    ap.add_argument('--dp', action='store_true', help='nn.DataParallel over all visible GPUs')
    a = ap.parse_args()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    import pandas as pd
    tab = pd.read_csv(os.path.join(a.data_dir, 'train_games.csv'), usecols=['start', 'n_moves'])
    pk = C.Packed('train', a.data_dir)
    rng = np.random.default_rng(0)
    render = C.Renderer(dev)
    model = C.RankNet(ch=a.ch, blocks=a.blocks).to(dev)
    if not a.no_cl:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    net = C.maybe_dp(model, a.dp)
    scaler = torch.amp.GradScaler('cuda')
    B = a.batch
    tg = tr = ts = 0.0
    for it in range(a.steps + 5):
        idx = rng.integers(0, len(tab), B)
        t0 = time.time()
        mv, cp = pk.gather(tab.start.to_numpy()[idx], tab.n_moves.to_numpy()[idx])
        t1 = time.time()
        mv_t, cp_t = torch.as_tensor(mv, device=dev), torch.as_tensor(cp, device=dev)
        n_t = torch.as_tensor(tab.n_moves.to_numpy()[idx], device=dev)
        z = torch.zeros(B, dtype=torch.long, device=dev)
        torch.cuda.synchronize()
        t2 = time.time()
        x = render(mv_t, cp_t, n_t, z, torch.randint(0, 8, (B,), device=dev), z)
        if a.no_cl:
            x = x.contiguous()
        if a.fp32:
            x = x.float()
        torch.cuda.synchronize()
        t3 = time.time()
        with torch.autocast('cuda', dtype=torch.float16, enabled=not a.fp32):
            out = net(x)
        loss = F.cross_entropy(out.float(), z % 10)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        t4 = time.time()
        if it >= 5:
            tg += t1 - t0
            tr += t3 - t2
            ts += t4 - t3
    s = a.steps
    print('%s x%d | %s %s | batch %d | ch %d blocks %d | per step:' % (
        torch.cuda.get_device_name(0), len(net.device_ids) if net is not model else 1,
        'NCHW' if a.no_cl else 'channels_last', 'fp32' if a.fp32 else 'fp16-amp', B, a.ch, a.blocks) + ' gather %.1f ms, render %.1f ms, train step %.1f ms -> %.0f games/s, max mem %.2f GB' % (
        1e3 * tg / a.steps, 1e3 * tr / a.steps, 1e3 * ts / a.steps, B * a.steps / (tg + tr + ts),
        torch.cuda.max_memory_allocated() / 2**30))


if __name__ == '__main__':
    main()
