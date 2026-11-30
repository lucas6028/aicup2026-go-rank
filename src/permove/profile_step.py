"""rank-015 diagnosis: why is a training step much slower than inference? Times variants of one train step
(channels_last on/off, fp32/fp16) on random planes, and prints the top CUDA ops of one profiled step.
    python -X utf8 src/permove/profile_step.py [--blocks 6 --ch 96 --batch 512]
"""
import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import NPLANES  # noqa: E402
from model import PerMoveNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--blocks', type=int, default=6)
    ap.add_argument('--ch', type=int, default=96)
    ap.add_argument('--batch', type=int, default=512)
    a = ap.parse_args()
    dev = torch.device('cuda')
    torch.backends.cudnn.benchmark = True
    B = a.batch
    x0 = (torch.rand(B, NPLANES, 19, 19, device=dev) < 0.1).float()
    legal = torch.rand(B, 361, device=dev) < 0.7
    label = torch.multinomial(legal.float(), 1).squeeze(1)
    y = torch.randint(0, 10, (B,), device=dev)
    for cl in (1, 0):
        for amp in (0, 1):
            model = PerMoveNet(NPLANES, ch=a.ch, blocks=a.blocks).to(dev)
            if cl:
                model = model.to(memory_format=torch.channels_last)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            scaler = torch.amp.GradScaler('cuda', enabled=bool(amp))
            x = x0.contiguous(memory_format=torch.channels_last) if cl else x0

            def step():
                with torch.autocast('cuda', dtype=torch.float16, enabled=bool(amp)):
                    lp, rl = model(x, label, legal)
                loss = -lp.gather(1, y[:, None]).mean() + F.cross_entropy(rl, y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

            def fwd():
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=bool(amp)):
                    model(x, label, legal)

            for f, name in ((step, 'train'), (fwd, 'fwd')):
                for _ in range(3):
                    f()
                torch.cuda.synchronize()
                t = time.time()
                for _ in range(5):
                    f()
                torch.cuda.synchronize()
                dt = (time.time() - t) / 5
                print('channels_last %d amp %d %-5s %7.1f ms/step  %6.0f pos/s' % (cl, amp, name, dt * 1e3, B / dt),
                      flush=True)
            if cl == 0 and amp == 0:
                from torch.profiler import ProfilerActivity, profile
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    step()
                    torch.cuda.synchronize()
                print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=15), flush=True)
            del model, opt
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
