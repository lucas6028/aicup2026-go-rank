"""Does the OPPONENT-side embedding of a game carry the OWNER's identity? (role cleanliness of the style encoders)
For pool-B games whose owner is a class: percentile rank and top-k rate of the owner's class row under the opponent-side embedding.
Chance: percentile 0.5, top-1 1/6452, top-50 0.0078. Identity only."""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
rng = np.random.default_rng(0)
for run in ['sid_val_d20', 'sid_val_w192']:
    d = os.path.join(R, 'data', 'sid', run)
    classes = open(os.path.join(d, 'classes.txt')).read().split()
    cls_of = np.full(len(players), -1); cls_of[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
    W = F.normalize(torch.load(os.path.join(d, 'best.pth'), map_location='cpu', weights_only=False)['model']['W'].float(), dim=1).cuda()
    tr = np.load(os.path.join(d, 'train_gids.npy')); va = np.load(os.path.join(d, 'val_gids.npy'))
    for name, pool in (('train games (owner side was trained on)', tr), ('held-out games', va)):
        rows = np.sort(rng.choice(pool, min(30000, len(pool)), replace=False))
        own_c = torch.as_tensor(cls_of[pid[rows]]).cuda()
        for side in ('opp', 'own'):
            e = torch.as_tensor(np.asarray(np.load(os.path.join(d, 'emb_train_%s.npy' % side), mmap_mode='r')[rows], np.float32)).cuda()
            s = e @ W.T
            so = s.gather(1, own_c[:, None])
            rank = (s > so).sum(1).float()
            print('%s | %s | %s-side embedding vs OWNER row: top-1 %.4f top-50 %.4f mean percentile %.4f' % (
                run, name, side, (rank == 0).float().mean().item(), (rank < 50).float().mean().item(), 1 - (rank / s.shape[1]).mean().item()))
