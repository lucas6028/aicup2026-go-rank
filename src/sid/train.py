"""rank-020 style encoder: which gallery player is playing this side of this game?

    python -X utf8 src/sid/train.py --out data/sid/run1 --epochs 14

- One example = one game seen from the side of a labelled gallery player (train_v2 minus calib, HD <= 1 games).
  The class is the PLAYER (not the level). No rank label is used anywhere in this script.
- Calib, dev and holdout players never appear as classes, and none of their games is an input.
- Input: the 260 planes of rank-013 (cnn_v2.common.Renderer), from that side's point of view. No symmetry
  augmentation: board orientation is a personal habit and so an identity cue.
- Head: pooled features + a small position-aware map -> L2-normalised embedding -> cosine classifier (fixed scale).
  The embedding is what gets used later: profiles of unseen players are mean embeddings.
- `--val-frac` of the games (random, seeded) are held out to pick the checkpoint and to calibrate match
  confidence later (data/sid/<run>/val_gids.npy).
- Resumable: `--resume` continues from last.pth (model, optimiser, epoch).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'cnn_v2'))
import common as C  # noqa: E402  (cnn_v2/common.py)
import oppid  # noqa: E402


class StyleNet(nn.Module):
    def __init__(self, ncls, ch=128, blocks=10, head=96, pos=8, emb=256, drop=0.2, scale=24.0):
        super().__init__()
        self.cfg = dict(ncls=ncls, ch=ch, blocks=blocks, head=head, pos=pos, emb=emb, drop=drop, scale=scale)
        self.stem = nn.Sequential(nn.Conv2d(C.CIN, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(*[C.Block(ch) for _ in range(blocks)])
        self.hconv = nn.Sequential(nn.Conv2d(ch, head, 1, bias=False), nn.BatchNorm2d(head), nn.ReLU(inplace=True))
        self.pconv = nn.Sequential(nn.Conv2d(ch, pos, 1, bias=False), nn.BatchNorm2d(pos), nn.ReLU(inplace=True))
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(2 * head + pos * C.NPT, emb)
        self.bn = nn.BatchNorm1d(emb)
        self.W = nn.Parameter(torch.randn(ncls, emb) * 0.05)
        self.scale = scale

    def embed(self, x):
        t = self.trunk(self.stem(x))
        h = self.hconv(t)
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3)), self.pconv(t).flatten(1)], 1).float()
        return F.normalize(self.bn(self.fc(self.drop(f))), dim=1)

    def logits(self, e):
        return self.scale * e @ F.normalize(self.W, dim=1).t()

    def forward(self, x):
        return self.logits(self.embed(x))


class GpuPacked:
    """The packed moves / cap arrays on the GPU with the same fixed-width gather as cnn_v2.common.Packed.
    This PC throttles the CPU hard while the GPU works, so the numpy gather was the bottleneck (2x slower)."""

    def __init__(self, packed, device):
        self.moves = torch.as_tensor(packed.moves, device=device)
        self.cap = torch.as_tensor(packed.cap, device=device)
        self.device = device

    def gather(self, start, n):
        """start, n: int64 tensors [B] on the device. Returns mv, cp int16 [B, L]; padding is PASS / -1."""
        L = int(min(C.LMAX, (int(n.max()) + 31) // 32 * 32))
        ar = torch.arange(L, device=self.device)
        valid = ar[None, :] < n[:, None]
        idx = torch.where(valid, start[:, None] + ar[None, :], torch.zeros((), dtype=torch.long, device=self.device))
        mv = torch.where(valid, self.moves[idx], torch.full((), C.PASS, dtype=torch.int16, device=self.device))
        cp = torch.where(valid, self.cap[idx], torch.full((), -1, dtype=torch.int16, device=self.device))
        return mv, cp


def log(msg, fh=None):
    line = '[%s] %s' % (time.strftime('%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    if fh:
        fh.write(line + '\n')
        fh.flush()


def select(val_frac, seed, min_games, all_players=False, exclude_parts=()):
    """Training table: gallery players' own games (HD <= 1). Returns (table, class names).
    exclude_parts (rank-024): every labelled player EXCEPT those parts is a class (leave-the-evaluated-players-out
    gallery, the local mirror of the test submission, where every labelled player is in the gallery)."""
    g, _ = oppid.load_train()
    part = g['player_id'].map(oppid.split_players()).to_numpy()
    keep = ~np.isin(part, list(exclude_parts)) if exclude_parts else ((part == 'gallery') | all_players)
    g = g[keep & (g['hd'] <= 1)].copy()
    cnt = g.groupby('player_id')['gid'].transform('size')
    g = g[cnt >= min_games].copy()
    cls, names = pd.factorize(g['player_id'], sort=True)
    g['cls'] = cls
    g['colour'] = (g['color'] == 'W').astype(np.int64)
    rng = np.random.default_rng(seed)
    g['val'] = rng.random(len(g)) < val_frac
    return g.reset_index(drop=True), np.asarray(names)


@torch.no_grad()
def evaluate(model, packed, tab, render, device, batch):
    model.eval()
    st, nm, co, hd, y = (torch.as_tensor(tab[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    order = torch.argsort(nm, stable=True)
    hit = nll = 0.0
    for s0 in range(0, len(tab), batch):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        x = render(mv, cp, nm[idx], co[idx], torch.zeros(len(idx), dtype=torch.long, device=device), hd[idx])
        with torch.autocast('cuda', dtype=torch.float16, enabled=render.half):   # the renderer emits fp16 on tensor-core GPUs
            lg = model(x)
        lg = lg.float()
        yy = y[idx]
        hit += (lg.argmax(1) == yy).sum().item()
        nll += F.cross_entropy(lg, yy, reduction='sum').item()
    model.train()
    return hit / len(tab), nll / len(tab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=14.0)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--smooth', type=float, default=0.1)
    ap.add_argument('--ch', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--emb', type=int, default=256)
    ap.add_argument('--scale', type=float, default=24.0)
    ap.add_argument('--warmup', type=int, default=800)
    ap.add_argument('--val-frac', type=float, default=0.04)
    ap.add_argument('--val-max', type=int, default=12000)
    ap.add_argument('--min-games', type=int, default=5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-steps', type=int, default=0, help='smoke test: stop after this many steps')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--all-players', action='store_true',
                    help='TEST SUBMISSION ONLY: every labelled player is a class (calib, dev and holdout too). '
                         'A model trained this way must never be used to score calib, dev or holdout.')
    ap.add_argument('--split-seed', type=int, default=-1,
                    help='rank-024: seed of the held-out game split (default: --seed). Lets a second init seed keep the '
                         'same held-out games, so two runs can be averaged and compared on identical queries.')
    ap.add_argument('--crop', type=float, default=0.0,
                    help='rank-024: probability that a training game is cut at a random move in [max(40, n/2), n] '
                         '(a second view of the same player; the full game is always used at inference).')
    ap.add_argument('--extra', default='',
                    help='rank-024 self-training: npz with gid, player_id = anonymous opponent sides that an earlier '
                         'recogniser gave to a class player. They are added to the training games (seen from the '
                         'opponent side); sides of held-out games are dropped.')
    ap.add_argument('--exclude-parts', default='',
                    help='rank-024: comma list of parts (calib, dev, holdout) left OUT; every other labelled player is a '
                         'class. The model may only score the excluded parts and the test set.')
    a = ap.parse_args()
    excl = tuple(x for x in a.exclude_parts.split(',') if x)
    assert not (excl and a.all_players), '--exclude-parts and --all-players are exclusive'
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'train.log'), 'a', encoding='utf8')
    T0 = time.time()
    log('args %s' % json.dumps(vars(a)), fh)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    log('device %s | torch %s' % (torch.cuda.get_device_name(0), torch.__version__), fh)

    g, names = select(a.val_frac, a.seed if a.split_seed < 0 else a.split_seed, a.min_games, a.all_players, excl)
    sp = oppid.split_players()
    if excl:
        assert not sp.reindex(names).isin(excl).any(), 'an excluded player is a class'
        log('LEAVE-OUT MODE: parts %s are not classes and none of their games is an input; classes by part %s. '
            'Score only the left-out parts and the test set with this model.' % (list(excl), sp.reindex(names).value_counts().to_dict()), fh)
    elif a.all_players:
        log('ALL-PLAYERS MODE (test submission only): classes by split %s. Never score calib / dev / holdout with this model.' % (
            sp.reindex(names).value_counts().to_dict()), fh)
    else:
        assert (sp.reindex(names) == 'gallery').all(), 'a non-gallery player is a class'
    tr = g[~g['val']].reset_index(drop=True)
    if a.extra:
        ex = np.load(a.extra)
        full, _ = oppid.load_train()
        e = full.iloc[ex['gid']][['gid', 'player_id', 'color', 'n_moves', 'start', 'hd']].copy()
        owner = e['player_id'].to_numpy()
        e['player_id'] = ex['player_id']
        cls_of = {p: i for i, p in enumerate(names)}
        assert e['player_id'].isin(cls_of).all() and (e['player_id'].to_numpy() != owner).all() and (e['hd'] <= 1).all(), 'bad self-training rows'
        if excl:
            assert not sp.reindex(owner).isin(excl).any(), 'a self-training side comes from a game of a left-out player'
        e['cls'] = e['player_id'].map(cls_of).to_numpy()
        e['colour'] = (e['color'] == 'B').astype(np.int64)           # the OPPONENT's colour: white (1) when the owner is black
        e = e[~e['gid'].isin(set(g.loc[g['val'], 'gid']))]
        log('SELF-TRAINING: +%d pseudo-labelled opponent sides (%.1f%% of the %d own games) from %s' % (len(e), 100 * len(e) / len(tr), len(tr), a.extra), fh)
        tr = pd.concat([tr[['gid', 'player_id', 'n_moves', 'start', 'hd', 'cls', 'colour']], e[['gid', 'player_id', 'n_moves', 'start', 'hd', 'cls', 'colour']]], ignore_index=True)
    va = g[g['val']]
    if len(va) > a.val_max:
        va = va.sample(a.val_max, random_state=a.seed)
    va = va.reset_index(drop=True)
    log(('CLASSES %d (ALL labelled players); train games %d, val games %d (of %d held out)' if a.all_players else
         'CLASSES %d (leave-out mode); train games %d, val games %d (of %d held out)' if excl else
         'LEAK GUARD: classes %d, all gallery (train_v2 minus calib); train games %d, val games %d (of %d held out)') % (
        len(names), len(tr), len(va), int(g['val'].sum())), fh)
    np.save(os.path.join(a.out, 'train_gids.npy'), g.loc[~g['val'], 'gid'].to_numpy(np.int64))   # own games only (profiles, class sizes)
    np.save(os.path.join(a.out, 'val_gids.npy'), g.loc[g['val'], 'gid'].to_numpy(np.int64))
    with open(os.path.join(a.out, 'classes.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')

    packed = GpuPacked(C.Packed('train', os.path.join(ROOT, 'data')), device)
    amp, cl = C.fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    model = StyleNet(len(names), ch=a.ch, blocks=a.blocks, emb=a.emb, scale=a.scale).to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(C.param_groups(model, a.wd), lr=a.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    log('model %s | params %.2fM | fp16 %s | channels_last %s' % (
        model.cfg, sum(p.numel() for p in model.parameters()) / 1e6, amp, cl), fh)

    st, nm, co, hd, lab = (torch.as_tensor(tr[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    N = len(tr)
    spe = N // a.batch
    total = int(a.epochs * spe)
    step, epoch0, history, best = 0, 0, [], float('inf')
    last = os.path.join(a.out, 'last.pth')
    if a.resume and os.path.exists(last):
        ck = torch.load(last, map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        step, epoch0, history, best = ck['step'], ck['epoch'], ck['history'], ck['best']
        log('RESUME from epoch %d step %d' % (epoch0, step), fh)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup))))

    crop_gen = torch.Generator(device=device)
    crop_gen.manual_seed(a.seed + 77)
    run_loss = torch.zeros((), device=device)
    run_acc = torch.zeros((), device=device)
    run_n, t_mark = 0, None
    model.train()
    for epoch in range(epoch0 + 1, int(math.ceil(a.epochs)) + 1):
        order = torch.as_tensor(np.random.default_rng([a.seed, epoch]).permutation(N), device=device)
        te = time.time()
        for b in range(spe):                                  # checkpoints are written at epoch ends only
            if step >= total or (a.max_steps and step >= a.max_steps):
                break
            idx = order[b * a.batch:(b + 1) * a.batch]
            nb = nm[idx]
            if a.crop > 0:
                lo = torch.clamp(nb // 2, min=40).minimum(nb)
                cut = lo + (torch.rand(len(idx), device=device, generator=crop_gen) * (nb - lo + 1).float()).long().minimum(nb - lo)
                nb = torch.where(torch.rand(len(idx), device=device, generator=crop_gen) < a.crop, cut, nb)
            mv_t, cp_t = packed.gather(st[idx], nb)
            x = render(mv_t, cp_t, nb, co[idx], torch.zeros(len(idx), dtype=torch.long, device=device), hd[idx])
            y = lab[idx]
            for gr in opt.param_groups:
                gr['lr'] = lr_at(step)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.detach()
            run_acc += (logits.detach().argmax(1) == y).float().mean()
            run_n += 1
            step += 1
            if step % 100 == 50 and t_mark is None:
                torch.cuda.synchronize()
                t_mark = (time.time(), step)
            if step % 500 == 0:
                torch.cuda.synchronize()
                rate = (step - t_mark[1]) / max(time.time() - t_mark[0], 1e-9) if t_mark else 0
                log('ep %d step %d/%d loss %.4f acc %.3f lr %.2e | %.0f games/s | eta %.1f h | mem %.2f GB' % (
                    epoch, step, total, (run_loss / run_n).item(), (run_acc / run_n).item(), lr_at(step),
                    rate * a.batch, (total - step) / max(rate, 1e-9) / 3600, torch.cuda.max_memory_allocated() / 2**30), fh)
                run_loss.zero_()
                run_acc.zero_()
                run_n = 0
        acc, nll = evaluate(model, packed, va, render, device, a.batch)
        history.append(dict(epoch=epoch, step=step, val_acc=acc, val_nll=nll, minutes=(time.time() - T0) / 60))
        log('EPOCH %d (step %d): held-out games top-1 %.4f nll %.4f (uniform %.2f) | epoch %.1f min' % (
            epoch, step, acc, nll, math.log(len(names)), (time.time() - te) / 60), fh)
        is_best = nll < best
        best = min(best, nll)
        ck = {'model': model.state_dict(), 'opt': opt.state_dict(), 'cfg': model.cfg, 'epoch': epoch, 'step': step,
              'history': history, 'best': best, 'args': vars(a)}
        torch.save(ck, last + '.tmp')
        os.replace(last + '.tmp', last)
        if is_best:
            torch.save({k: ck[k] for k in ('model', 'cfg', 'epoch', 'step', 'history', 'args')}, os.path.join(a.out, 'best.pth'))
            log('  new best -> best.pth', fh)
        with open(os.path.join(a.out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
        if step >= total or (a.max_steps and step >= a.max_steps):
            break
    log('DONE: %d steps, best held-out nll %.4f, wall %.2f h' % (step, best, (time.time() - T0) / 3600), fh)
    fh.close()


if __name__ == '__main__':
    main()
