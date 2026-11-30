"""Measure Kaggle hardware and the tutorial models' step time before committing GPU quota to a long run."""
import os, shutil, sys, time
from pathlib import Path

import torch
import torch.nn as nn

print('torch', torch.__version__, '| cuda', torch.version.cuda, '| archs', torch.cuda.get_arch_list())
print('cpus', os.cpu_count(), '| affinity', len(os.sched_getaffinity(0)))
mem = dict(l.split(':', 1) for l in open('/proc/meminfo'))
print('RAM total', mem['MemTotal'].strip(), '| available', mem['MemAvailable'].strip())
for p in ('/kaggle/working', '/tmp', '/dev/shm'):
    u = shutil.disk_usage(p)
    print(f'disk {p}: free {u.free / 2**30:.1f} GiB of {u.total / 2**30:.1f} GiB')
n = torch.cuda.device_count()
for i in range(n):
    p = torch.cuda.get_device_properties(i)
    print(f'gpu{i}: {p.name} sm_{p.major}{p.minor} {p.total_memory / 2**30:.1f} GiB')
cap = torch.cuda.get_device_capability(0)
if f'sm_{cap[0]}{cap[1]}' not in torch.cuda.get_arch_list():
    sys.exit(f'!! this torch build has no kernels for sm_{cap[0]}{cap[1]}')
print('native bf16:', torch.cuda.is_bf16_supported(including_emulation=False))

src = next(Path('/kaggle/input').rglob('network.py')).parent
sys.path.insert(0, str(src))
from network import GoRankResNet, GoPlayerResNet

dev = torch.device('cuda')


def bench(make, x, loss_fn, mode, steps=12):
    torch.manual_seed(0)
    model = make().to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda', enabled=mode == 'fp16')
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(steps):
        torch.cuda.synchronize(); t = time.time()
        with torch.autocast('cuda', dtype=torch.float16, enabled=mode == 'fp16'):
            loss = loss_fn(model(x))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        torch.cuda.synchronize(); times.append(time.time() - t)
    step = sorted(times[3:])[len(times[3:]) // 2]
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, opt
    torch.cuda.empty_cache()
    return step, peak, torch.isfinite(loss).item()


# Rank model: binary-plane input like the real features, batch 256 as in the baseline
xr = (torch.rand(256, 500, 19, 19, device=dev) < 0.05).float()
yr = torch.randint(0, 10, (256,), device=dev)
ce = nn.CrossEntropyLoss()
for mode in ('fp32', 'fp16'):
    s, peak, ok = bench(GoRankResNet, xr, lambda out: ce(out, yr), mode)
    print(f'rank  bs256 {mode}: {s * 1000:.0f} ms/step, peak {peak:.2f} GiB, finite {ok}, '
          f'~{900_000 / 256 * s / 3600:.2f} h/epoch (GPU only)')

# Player model: one triplet step, 3 x 100 windows
xp = (torch.rand(300, 17, 19, 19, device=dev) < 0.1).float()
tl = nn.TripletMarginLoss(margin=0.5)
for mode in ('fp32', 'fp16'):
    s, peak, ok = bench(GoPlayerResNet, xp, lambda out: tl(*out.split(100)), mode)
    print(f'player 3x100 {mode}: {s * 1000:.0f} ms/step, peak {peak:.2f} GiB, finite {ok}, '
          f'~{15_000 * s / 3600:.2f} h/epoch (GPU only)')
