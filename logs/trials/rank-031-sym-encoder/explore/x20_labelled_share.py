"""What share of the anonymous opponents are labelled players? Identity only; no rank label.

Encoder = validation gallery (calib players are no classes). Three kinds of sides the encoder never trained on:
  (i)   OWN sides of held-out games of class players  -> every one is a class            (labelled share 1)
  (iii) OWN sides of calib players' games             -> none is a class                 (labelled share 0)
  (ii)  OPPONENT sides of the held-out games          -> unknown share f
The softmax over the classes (cosine head, scale 24) gives each side a top probability. The histogram of (ii) is
fitted as f * (i) + (1 - f) * (iii). Also printed: the same with (i) re-weighted to players of every file size
equally likely per game (no change by construction) and the top-probability quantiles."""
import os, sys
import numpy as np
import torch
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid
torch.set_num_threads(4)
RUN = sys.argv[1] if len(sys.argv) > 1 else 'sid_val_d20_sym'
g, _ = oppid.load_train(); N = len(g)
pid, players = g['player_id'].factorize()
cls = open('data/sid/%s/classes.txt' % RUN, encoding='utf8').read().split()
cidx = {p: i for i, p in enumerate(cls)}
ck = torch.load('data/sid/%s/best.pth' % RUN, map_location='cpu', weights_only=False)
W = torch.nn.functional.normalize(ck['model']['W'].float(), dim=1); scale = float(ck['cfg'].get('scale', 24.0)) if isinstance(ck.get('cfg'), dict) else 24.0
print('%s: classes %d | scale %.1f' % (RUN, len(cls), scale), flush=True)
vg = np.sort(np.load('data/sid/%s/val_gids.npy' % RUN))
incls = np.array([p in cidx for p in players])
rng = np.random.default_rng(0)
out_rows = np.flatnonzero(~incls[pid]); out_rows = np.sort(rng.choice(out_rows, min(len(out_rows), 30000), replace=False))
eo = np.load('data/sid/%s/emb_train_own.npy' % RUN, mmap_mode='r'); ep = np.load('data/sid/%s/emb_train_opp.npy' % RUN, mmap_mode='r')
def probs(e, rows):
    x = torch.tensor(np.asarray(e[rows], np.float32)); x = torch.nn.functional.normalize(x, dim=1)
    out_p, out_a, out_e = [], [], []
    for a in range(0, len(rows), 4096):
        lg = scale * x[a:a + 4096] @ W.t(); p = torch.softmax(lg, 1)
        m, i = p.max(1); out_p.append(m.numpy()); out_a.append(i.numpy()); out_e.append((-(p * torch.log(p.clamp_min(1e-12))).sum(1)).numpy())
    return np.concatenate(out_p), np.concatenate(out_a), np.concatenate(out_e)
p1, a1, h1 = probs(eo, vg)
true = np.array([cidx[players[pid[r]]] for r in vg])
p3, a3, h3 = probs(eo, out_rows)
p2, a2, h2 = probs(ep, vg)
p2c, _, h2c = probs(ep, out_rows)
q = lambda x: np.round(np.quantile(x, [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]), 3)
print('(i)   own sides, class players, held-out games  n %5d | top-1 correct %.3f | top prob quantiles %s | mean %.3f | > 0.5: %.3f | entropy mean %.3f' % (len(vg), (a1 == true).mean(), q(p1), p1.mean(), (p1 > 0.5).mean(), h1.mean()))
print('(iii) own sides, players who are no class       n %5d |                     | top prob quantiles %s | mean %.3f | > 0.5: %.3f | entropy mean %.3f' % (len(out_rows), q(p3), p3.mean(), (p3 > 0.5).mean(), h3.mean()))
print('(ii)  opponent sides of the held-out games      n %5d |                     | top prob quantiles %s | mean %.3f | > 0.5: %.3f | entropy mean %.3f' % (len(vg), q(p2), p2.mean(), (p2 > 0.5).mean(), h2.mean()))
print('(ii\') opponent sides in the no-class players\' games n %5d |                   | top prob quantiles %s | mean %.3f | > 0.5: %.3f | entropy mean %.3f' % (len(out_rows), q(p2c), p2c.mean(), (p2c > 0.5).mean(), h2c.mean()))
bins = np.linspace(0, 1, 21)
def hist(x): return np.histogram(x, bins)[0] / len(x)
for name, (x1, x2, x3) in (('top probability', (p1, p2, p3)), ('entropy', (h1 / 9.0, h2 / 9.0, h3 / 9.0))):
    H1, H2, H3 = hist(np.clip(x1, 0, 1)), hist(np.clip(x2, 0, 1)), hist(np.clip(x3, 0, 1))
    d = H1 - H3; f = float(((H2 - H3) * d).sum() / (d * d).sum())
    resid = np.abs(H2 - (f * H1 + (1 - f) * H3)).sum()
    print('mixture fit on the %s histogram: labelled share f = %.3f (L1 misfit %.3f; misfit at f = 0.3: %.3f, at f = 1: %.3f)' % (
        name, f, resid, np.abs(H2 - (0.3 * H1 + 0.7 * H3)).sum(), np.abs(H2 - H1).sum()))
print('moment fit: f from the mean top probability %.3f | from the share above 0.5: %.3f | from the share above 0.9: %.3f' % (
    (p2.mean() - p3.mean()) / (p1.mean() - p3.mean()), ((p2 > 0.5).mean() - (p3 > 0.5).mean()) / ((p1 > 0.5).mean() - (p3 > 0.5).mean()),
    ((p2 > 0.9).mean() - (p3 > 0.9).mean()) / ((p1 > 0.9).mean() - (p3 > 0.9).mean())))
