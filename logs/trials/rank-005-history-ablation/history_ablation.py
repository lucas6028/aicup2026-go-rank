"""rank-005: does the rank CNN use the move history, or mostly the final position?

Same 2,000 local val questions as rank-003 (load_val, 200 per level, seed 0), same
checkpoint. Each game is parsed once, then the model runs on several versions of the
same input:

  zero_K    keep the last K boards, set every earlier plane to 0
            (zero_250 is the normal input and must reproduce rank-003's val logits)
  repeat_1  all 250 boards replaced by copies of the final board

Both kinds of blanking are inputs the model never saw in training, so a drop can mean
"history matters" or just "out of distribution". A small drop is the clear result.

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-005-history-ablation\\history_ablation.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))     # Task2_Project
sys.path.insert(0, os.path.join(PROJ, 'src'))
sys.path.insert(0, os.path.join(PROJ, 'tutorial'))

import numpy as np

from rank_logits import load_val, LEVELS, GPU_BATCH     # noqa: E402  (also puts tutorial/ on sys.path)
from rank_infer import sgf_to_features                  # noqa: E402

KEEP = [250, 100, 25, 1]
VARIANTS = ['zero_%d' % k for k in KEEP] + ['repeat_1']
NPROC = 3


def variants(x):
    """x: float tensor (B, 500, 19, 19) on the GPU -> {name: input}."""
    out = {}
    for k in KEEP:
        v = x.clone()
        v[:, :500 - 2 * k] = 0
        out['zero_%d' % k] = v
    out['repeat_1'] = x[:, 498:500].repeat(1, 250, 1, 1)
    return out


def main():
    import torch
    from multiprocessing import Pool
    from network import GoRankResNet

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = GoRankResNet(num_classes=len(LEVELS))
    ckpt = os.path.join(PROJ, 'tutorial', 'rank-trained-models', 'best_model.pth')
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    net.eval().to(device)
    print('device', device, '| ckpt', ckpt, flush=True)

    qids, labels, sgfs, gq = load_val(per_level=200, seed=0)
    print('val: %d questions, %d games' % (len(qids), len(sgfs)), flush=True)

    logits = {n: np.full((len(sgfs), len(LEVELS)), np.nan, np.float32) for n in VARIANTS}
    buf, idx = [], []
    t0 = time.time()
    with Pool(NPROC) as pool:
        for i, f in enumerate(pool.imap(sgf_to_features, sgfs, chunksize=8)):
            if f is not None:
                buf.append(f)
                idx.append(i)
            if buf and (len(buf) == GPU_BATCH or i == len(sgfs) - 1):
                x = torch.from_numpy(np.stack(buf)).float().to(device)
                with torch.no_grad():
                    for name, v in variants(x).items():
                        logits[name][idx] = net(v).float().cpu().numpy()
                buf, idx = [], []
            if (i + 1) % 2000 == 0:
                print('  %d/%d games  %.0f s' % (i + 1, len(sgfs), time.time() - t0), flush=True)
    print('done: %d games, %d parse failures, %.0f s'
          % (len(sgfs), int(np.isnan(logits['zero_250'][:, 0]).sum()), time.time() - t0), flush=True)

    path = os.path.join(HERE, 'ablation_logits_val.npz')
    np.savez(path, qids=qids, labels=labels, gq=gq, **logits)
    print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
