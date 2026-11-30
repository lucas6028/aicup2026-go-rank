"""rank-008: per-game logits of the S002/S003 CNN (rank-001 best_model.pth) on the same held-out
questions as humansl_logp.py, as a reference for score_pilot.py --cnn.

The CNN was trained on a by-game split, so it has seen other games (and maybe these very games)
of every held-out player. Its score here is optimistic.

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-008-humansl-pilot\\cnn_on_heldout.py --per-level 40 --out <npz>
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(PROJ, 'src'))
sys.path.insert(0, os.path.join(PROJ, 'tutorial'))

import numpy as np

from heldout_questions import load_heldout          # noqa: E402
from rank_logits import LEVELS, run                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--per-level', type=int, required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import torch
    from network import GoRankResNet
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = GoRankResNet(num_classes=len(LEVELS))
    net.load_state_dict(torch.load(os.path.join(PROJ, 'tutorial', 'rank-trained-models', 'best_model.pth'),
                                   map_location='cpu'))
    net.eval().to(device)
    qids, labels, sgfs, colors, gq = load_heldout(per_level=args.per_level)
    print('%d questions, %d games' % (len(qids), len(sgfs)), flush=True)
    logits = run(net, device, sgfs, 'heldout', 3)
    np.savez(args.out, qids=qids.astype(str), labels=labels, gq=gq, logits=logits)
    print('wrote', args.out, flush=True)


if __name__ == '__main__':
    main()
