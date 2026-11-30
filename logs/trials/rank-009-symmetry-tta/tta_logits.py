"""rank-009: does averaging the rank CNN over the 8 board symmetries help?

Same checkpoint as S002/S003 (rank-001 best_model.pth), same 2,000 local val questions as
rank-003 (load_val, 200 per level, seed 0), and the 800 test questions. Each game is parsed
once; the model then runs on the 8 rotations/reflections of the input (all 500 planes
transformed together). Symmetry 0 is the identity and must reproduce rank-003's logits.

Writes, in this folder:
  tta_logits_<split>.npz       qids, labels, gq, logits (n_games, 8, 10) raw logits per symmetry
  <variant>/rank_logits_<split>.npz   the rank_logits.py format, so src/rank_aggregate.py can
                                       score a variant and write a submission directly:
      sym0         identity only (= rank-003)
      mean8        mean over the 8 symmetries of log-softmax   (primary variant, chosen in advance)
      mean8prob    log of the mean over the 8 symmetries of softmax  (secondary)

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-009-symmetry-tta\\tta_logits.py
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))     # Task2_Project
sys.path.insert(0, os.path.join(PROJ, 'src'))
sys.path.insert(0, os.path.join(PROJ, 'tutorial'))

import numpy as np

from rank_logits import load_val, load_test, LEVELS, GPU_BATCH     # noqa: E402
from rank_infer import sgf_to_features                              # noqa: E402

NPROC = 3
NSYM = 8


def sym(x, s):
    """s in 0..7: rotate by 90*(s%4) degrees, after a left-right flip when s >= 4."""
    import torch
    if s >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, s % 4, dims=(-2, -1))


def run(net, device, sgfs, tag):
    import torch
    from multiprocessing import Pool
    out = np.full((len(sgfs), NSYM, len(LEVELS)), np.nan, np.float32)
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
                    for s in range(NSYM):
                        out[idx, s] = net(sym(x, s).contiguous()).float().cpu().numpy()
                buf, idx = [], []
            if (i + 1) % 2000 == 0:
                print('  %s %d/%d games  %.0f s' % (tag, i + 1, len(sgfs), time.time() - t0), flush=True)
    print('  %s done: %d games, %d parse failures, %.0f s'
          % (tag, len(sgfs), int(np.isnan(out[:, 0, 0]).sum()), time.time() - t0), flush=True)
    return out


def log_softmax(z):
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def variants(raw):
    lsm = log_softmax(raw.astype(np.float64))
    return {
        'sym0': raw[:, 0],
        'mean8': lsm.mean(1).astype(np.float32),
        'mean8prob': np.log(np.exp(lsm).mean(1)).astype(np.float32),
    }


def main():
    import torch
    from network import GoRankResNet

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = GoRankResNet(num_classes=len(LEVELS))
    ckpt = os.path.join(PROJ, 'tutorial', 'rank-trained-models', 'best_model.pth')
    net.load_state_dict(torch.load(ckpt, map_location='cpu'))
    net.eval().to(device)
    print('device', device, '| ckpt', ckpt, flush=True)

    test_dir = os.path.join(PROJ, '..', 'Go_Dataset', 'task2_tests')
    for tag in ('val', 'test'):
        if tag == 'val':
            qids, labels, sgfs, gq = load_val(per_level=200, seed=0)
        else:
            qids, labels, sgfs, gq = load_test(test_dir)
        print('%s: %d questions, %d games' % (tag, len(qids), len(sgfs)), flush=True)
        raw = run(net, device, sgfs, tag)
        np.savez(os.path.join(HERE, 'tta_logits_%s.npz' % tag), qids=qids, labels=labels, gq=gq, logits=raw)

        ref = os.path.join(PROJ, 'logs', 'trials', 'rank-003-aggregation-rules', 'rank_logits_%s.npz' % tag)
        if os.path.exists(ref):
            r = np.load(ref)
            same_q = len(r['qids']) == len(qids) and (r['qids'] == qids).all() and (r['gq'] == gq).all()
            print('  sanity: sym0 vs rank-003 %s logits: same questions %s, max abs diff %.3g'
                  % (tag, same_q, float(np.nanmax(np.abs(r['logits'] - raw[:, 0])))), flush=True)
        for name, lg in variants(raw).items():
            os.makedirs(os.path.join(HERE, name), exist_ok=True)
            np.savez(os.path.join(HERE, name, 'rank_logits_%s.npz' % tag),
                     qids=qids, labels=labels, gq=gq, logits=lg)
        print('  wrote tta_logits_%s.npz and %s' % (tag, ', '.join(variants(raw))), flush=True)


if __name__ == '__main__':
    main()
