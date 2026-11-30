"""rank-024 fpp: train the personal-policy head and one vector per labelled player (identity only, no rank label).

    python -X utf8 src/fpp/train.py --out data/fpp/pilot --minutes 100

- Classes and games: exactly those of a style-encoder run (`--classes-from data/sid/run1`): its classes.txt and
  train_gids.npy. For run1 that is the validation gallery (train_v2 minus calib), so calib, dev and holdout players
  are never classes and none of their games is an input; the run's val_gids stay held out for identification tests.
- The trunk is the frozen rank-015 permove model (trained on train_v2 minus calib).
- Loss: cross-entropy of the played move under softmax(base + u_X . G); with probability --udrop the player's
  vector is zeroed so that `base` alone stays a proper population policy.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--trunk', default=os.path.join(C.DATA, 'preds', 'permove', 'pc', 'model.pt'))
    ap.add_argument('--classes-from', default=os.path.join(C.DATA, 'sid', 'run1'))
    ap.add_argument('--minutes', type=float, default=100.0)
    ap.add_argument('--games', type=int, default=128, help='games per step')
    ap.add_argument('--per-game', type=int, default=8, help='positions per game per step')
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--hid', type=int, default=128)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--ulr', type=float, default=1e-2)
    ap.add_argument('--udrop', type=float, default=0.1)
    ap.add_argument('--l2', type=float, default=1e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'train.log'), 'a', encoding='utf8')

    def say(m):
        line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), m)
        print(line, flush=True)
        fh.write(line + '\n')
        fh.flush()

    say('args %s' % json.dumps(vars(a)))
    dev = torch.device('cuda')
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    names = [l.strip() for l in open(os.path.join(a.classes_from, 'classes.txt')) if l.strip()]
    cls_of = {p: i for i, p in enumerate(names)}
    g = C.games_table()
    tr = g.iloc[np.load(os.path.join(a.classes_from, 'train_gids.npy'))]
    assert (tr['part'] == 'gallery').all() and tr['player_id'].isin(cls_of).all() and (tr['hd'] <= 1).all(), 'leak guard'
    say('LEAK GUARD: %d classes, %d training games, all gallery players (parts: %s)' % (
        len(names), len(tr), tr['part'].value_counts().to_dict()))
    T = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
    st, nm, co, hd, cl = T(tr['start']), T(tr['n_moves']), T(tr['colour']), T(tr['hd']), T(tr['player_id'].map(cls_of))
    N = len(tr)
    trunk = C.load_trunk(a.trunk, dev)
    bld = C.builder('train', dev)
    head = C.Head(C.feat_dim(trunk), d=a.d, hid=a.hid).to(dev)
    U = torch.zeros(len(names), a.d, device=dev, requires_grad=True)
    opt = torch.optim.Adam([{'params': head.parameters(), 'lr': a.lr}, {'params': [U], 'lr': a.ulr}])
    budget = a.minutes * 60
    t0 = time.time()
    step, seen = 0, 0
    acc = dict(ce=0.0, ce0=0.0, top1=0.0, n=0)
    gen = torch.Generator(device=dev)
    gen.manual_seed(a.seed)
    while True:
        el = time.time() - t0
        frac = el / budget
        if frac >= 1 or (a.max_steps and step >= a.max_steps):
            break
        sc = 0.5 * (1 + math.cos(math.pi * frac)) * 0.98 + 0.02
        warm = min(1.0, (step + 1) / 300)
        opt.param_groups[0]['lr'] = a.lr * sc * warm
        opt.param_groups[1]['lr'] = a.ulr * sc * warm
        gi = torch.randint(0, N, (a.games,), device=dev, generator=gen).repeat_interleave(a.per_game)
        cnt = (nm[gi] - co[gi] + 1) // 2
        t = co[gi] + 2 * (torch.rand(len(gi), device=dev, generator=gen) * cnt).long().clamp(max=cnt.max() - 1).minimum(cnt - 1)
        x, label, legal = bld.build(st[gi], t, co[gi], None, hd[gi])
        z = C.trunk_feats(trunk, x)
        base, G = head(z, legal)
        u = U[cl[gi]]
        keep = (torch.rand(len(gi), 1, device=dev, generator=gen) >= a.udrop).float()
        logits = base + torch.einsum('bd,bdp->bp', u * keep, G)
        ce = F.cross_entropy(logits, label)
        loss = ce + a.l2 * (u ** 2).sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1
        seen += len(gi)
        with torch.no_grad():
            acc['ce'] += ce.item()
            acc['ce0'] += F.cross_entropy(base, label).item()
            acc['top1'] += (logits.argmax(1) == label).float().mean().item()
            acc['n'] += 1
        if step % 200 == 0:
            n = acc['n']
            say('step %d seen %.2fM | ce %.4f base-only %.4f adv %.4f top1 %.3f | |u| %.3f | %.0f pos/s | %.0f%%' % (
                step, seen / 1e6, acc['ce'] / n, acc['ce0'] / n, (acc['ce0'] - acc['ce']) / n, acc['top1'] / n,
                U.detach().norm(dim=1).mean().item(), seen / (time.time() - t0), 100 * frac))
            acc = dict(ce=0.0, ce0=0.0, top1=0.0, n=0)
        if step % 2000 == 0:
            torch.save({'head': head.state_dict(), 'cfg': head.cfg, 'U': U.detach().cpu(), 'names': names, 'step': step,
                        'seen': seen, 'args': vars(a)}, os.path.join(a.out, 'model.pt'))
    torch.save({'head': head.state_dict(), 'cfg': head.cfg, 'U': U.detach().cpu(), 'names': names, 'step': step,
                'seen': seen, 'args': vars(a)}, os.path.join(a.out, 'model.pt'))
    say('DONE: %d steps, %.2fM positions, %.1f min' % (step, seen / 1e6, (time.time() - t0) / 60))


if __name__ == '__main__':
    main()
