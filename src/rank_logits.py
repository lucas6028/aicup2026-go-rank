"""Save per-game rank logits for the test set and/or local validation questions.

Rules for turning these into one answer per question live in src/rank_aggregate.py,
so trying a new rule needs no new inference.

Validation questions come from the 100k-game val split the Kaggle training run held
out: the tutorial's pandas sample(frac=1, random_state=42) over the concatenated
train_*.csv. They are grouped by player, 5-20 games each, with an equal count per
level. Those players also have games in the training split, so treat local scores
as relative (rule A vs rule B), not as a leaderboard estimate.

torch is imported inside main() so the spawned Pool workers, which re-run this
module's top level on Windows, only load numpy/pandas/sgfmill.

Usage (from Task2_Project/):
    .venv\\Scripts\\python.exe -X utf8 src\\rank_logits.py --out logs\\trials\\rank-003-aggregation-rules test val
"""
import argparse
import glob
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUT = os.path.join(ROOT, 'tutorial')
sys.path.insert(0, TUT)

import numpy as np
import pandas as pd

from rank_infer import sgf_to_features

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
GPU_BATCH = 128


def load_test(test_dir):
    qids, sgfs, gq = [], [], []
    for split in ('public', 'private'):
        d = pd.read_csv(os.path.join(test_dir, 'rank_prediction_test_%s.csv' % split))
        sgf_cols = [c for c in d.columns if c.startswith('sgf_')]
        for _, r in d.iterrows():
            qi = len(qids)
            qids.append(r['question_id'])
            for c in sgf_cols:
                if pd.notna(r[c]) and str(r[c]).strip():
                    sgfs.append(r[c])
                    gq.append(qi)
    return np.array(qids), np.full(len(qids), -1), sgfs, np.array(gq)


def load_val(per_level, seed):
    files = sorted(glob.glob(os.path.join(TUT, 'training', 'train_*.csv')))
    parts = [pd.read_csv(f, usecols=['player_id', 'rank']) for f in files]
    starts = np.cumsum([0] + [len(p) for p in parts])
    small = pd.concat(parts, ignore_index=True)
    order = small.sample(frac=1.0, random_state=42).index.to_numpy()
    val = small.loc[np.sort(order[:100_000])].copy()
    val['pos'] = val.index.to_numpy()
    print('val split', len(val), val['rank'].value_counts().to_dict(), flush=True)

    rng = np.random.default_rng(seed)
    chosen = []
    for lv in LEVELS:
        g = val[val['rank'] == lv].groupby('player_id')['pos'].apply(np.array)
        g = g[g.map(len) >= 5]
        for p in rng.permutation(g.index.to_numpy())[:per_level]:
            pos = g[p]
            k = min(int(rng.integers(5, 21)), len(pos))
            chosen.append((LEVELS.index(lv), rng.choice(pos, k, replace=False)))

    # Read sgf_content only for the sampled rows, one file at a time, to keep memory low.
    need = np.sort(np.concatenate([c[1] for c in chosen]))
    sgf_of = {}
    for fi, f in enumerate(files):
        lo, hi = starts[fi], starts[fi + 1]
        sel = need[(need >= lo) & (need < hi)]
        if len(sel):
            col = pd.read_csv(f, usecols=['sgf_content'])['sgf_content'].to_numpy()
            for p in sel:
                sgf_of[int(p)] = col[p - lo]
            del col
    qids, labels, sgfs, gq = [], [], [], []
    for qi, (lab, pos) in enumerate(chosen):
        qids.append('val_%05d' % qi)
        labels.append(lab)
        for p in pos:
            sgfs.append(sgf_of[int(p)])
            gq.append(qi)
    return np.array(qids), np.array(labels), sgfs, np.array(gq)


def run(net, device, sgfs, tag, nproc):
    import torch
    from multiprocessing import Pool
    out = np.full((len(sgfs), len(LEVELS)), np.nan, np.float32)
    buf, idx = [], []
    t0 = time.time()
    with Pool(nproc) as pool:
        for i, f in enumerate(pool.imap(sgf_to_features, sgfs, chunksize=8)):
            if f is not None:
                buf.append(f)
                idx.append(i)
            if buf and (len(buf) == GPU_BATCH or i == len(sgfs) - 1):
                x = torch.from_numpy(np.stack(buf)).float().to(device)
                with torch.no_grad():
                    out[idx] = net(x).float().cpu().numpy()
                buf, idx = [], []
            if (i + 1) % 2000 == 0:
                print('  %s %d/%d games  %.0f s' % (tag, i + 1, len(sgfs), time.time() - t0), flush=True)
    print('  %s done: %d games, %d parse failures, %.0f s'
          % (tag, len(sgfs), int(np.isnan(out[:, 0]).sum()), time.time() - t0), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('splits', nargs='+', choices=['test', 'val'])
    ap.add_argument('--out', required=True, help='trial folder; writes rank_logits_<split>.npz there')
    ap.add_argument('--ckpt', default=os.path.join(TUT, 'rank-trained-models', 'best_model.pth'))
    ap.add_argument('--test-dir', default=os.path.join(ROOT, '..', 'Go_Dataset', 'task2_tests'))
    ap.add_argument('--val-per-level', type=int, default=200)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nproc', type=int, default=3, help='parser processes; keep low, RAM is tight')
    args = ap.parse_args()

    import torch
    from network import GoRankResNet
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = GoRankResNet(num_classes=len(LEVELS))
    net.load_state_dict(torch.load(args.ckpt, map_location='cpu'))
    net.eval().to(device)
    os.makedirs(args.out, exist_ok=True)
    print('device', device, '| ckpt', args.ckpt, flush=True)

    for tag in args.splits:
        if tag == 'test':
            qids, labels, sgfs, gq = load_test(args.test_dir)
        else:
            qids, labels, sgfs, gq = load_val(args.val_per_level, args.seed)
        print('%s: %d questions, %d games' % (tag, len(qids), len(sgfs)), flush=True)
        logits = run(net, device, sgfs, tag, args.nproc)
        path = os.path.join(args.out, 'rank_logits_%s.npz' % tag)
        np.savez(path, qids=qids, labels=labels, gq=gq, logits=logits)
        print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
