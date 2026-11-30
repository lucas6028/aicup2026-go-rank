"""rank-030 pilot: a MOVE-SEQUENCE style encoder (transformer over the moves of one game) as a different kind of
recogniser from the snapshot CNN of src/sid/train.py. Identity only: the class is the player, no rank label is read.

    python -X utf8 logs/trials/rank-030-prior-shift/seq_pilot.py --out data/sid/seq_val_pilot --epochs 4

Same classes and the same held-out games as the validation-gallery CNN members (select(..., seed 2026)): gallery =
train_v2 minus calib, HD <= 1 games; calib / dev / holdout players are never classes or inputs.
One token per move: point, own / opponent, move number, displacement from the previous move and from the mover's own
previous move, "this stone is captured later". Pooled over the player's OWN moves -> embedding -> cosine classifier.
At the end: emb_val.npy (float16 [V, emb]) for the held-out games in val_gids.npy order, for the ensemble check."""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'cnn_v2'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'sid'))
import common as C  # noqa: E402
import oppid  # noqa: E402
import train as T  # noqa: E402  (src/sid/train.py: select, GpuPacked, log)

PASS, NPT, SIZE = C.PASS, C.NPT, C.SIZE
AMP_EVAL = False


class SeqNet(nn.Module):
    def __init__(self, ncls, d=256, layers=6, heads=8, ff=1024, emb=256, drop=0.1, scale=24.0, lmax=320):
        super().__init__()
        self.cfg = dict(ncls=ncls, d=d, layers=layers, heads=heads, ff=ff, emb=emb, drop=drop, scale=scale, lmax=lmax)
        self.pt = nn.Embedding(NPT + 1, d)
        self.side = nn.Embedding(2, d)
        self.num = nn.Embedding(lmax + 1, d)
        self.rel1 = nn.Embedding(37 * 37 + 1, d)       # displacement from the previous move (the opponent's)
        self.rel2 = nn.Embedding(37 * 37 + 1, d)       # displacement from the mover's own previous move
        self.capd = nn.Embedding(2, d)
        self.colour = nn.Embedding(2, d)
        self.norm_in = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=drop, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d)
        self.drop = nn.Dropout(0.2)
        self.fc = nn.Linear(2 * d, emb)
        self.bn = nn.BatchNorm1d(emb)
        self.W = nn.Parameter(torch.randn(ncls, emb) * 0.05)
        self.scale, self.lmax = scale, lmax

    @staticmethod
    def _rel(mv, k):
        """index of the displacement between move i and move i-k (37*37 = none)."""
        y, x = mv // SIZE, mv % SIZE
        prev = torch.roll(mv, k, 1)
        py, px = prev // SIZE, prev % SIZE
        r = (y - py + 18) * 37 + (x - px + 18)
        bad = (mv >= NPT) | (prev >= NPT)
        bad[:, :k] = True
        return torch.where(bad, torch.full_like(r, 37 * 37), r)

    def embed(self, mv, cp, n, colour):
        """mv, cp long [B, L]; n, colour long [B] (colour 0 = the player is black)."""
        L = min(mv.shape[1], self.lmax)
        mv, cp = mv[:, :L], cp[:, :L]
        i = torch.arange(L, device=mv.device)
        valid = i[None, :] < n[:, None]
        own = ((i[None, :] & 1) == colour[:, None])
        x = (self.pt(mv.clamp(max=NPT)) + self.side(own.long()) + self.num(i)[None] + self.rel1(self._rel(mv, 1)) +
             self.rel2(self._rel(mv, 2)) + self.capd(((cp >= 0) & (cp < n[:, None])).long()) + self.colour(colour)[:, None, :])
        h = self.norm_out(self.enc(self.norm_in(x), src_key_padding_mask=~valid))
        m = (valid & own).unsqueeze(-1)
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1)
        mx = h.masked_fill(~m, -1e4).amax(1)
        return F.normalize(self.bn(self.fc(self.drop(torch.cat([mean, mx], 1).float())).float()), dim=1)

    def forward(self, mv, cp, n, colour):
        return self.scale * self.embed(mv, cp, n, colour) @ F.normalize(self.W, dim=1).t()


@torch.no_grad()
def run_eval(model, packed, tab, device, batch, want_emb=False):
    model.eval()
    st, nm, co, y = (torch.as_tensor(tab[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'cls'))
    order = torch.argsort(nm, stable=True)
    hit = nll = 0.0
    embs = torch.zeros(len(tab), model.cfg['emb'], dtype=torch.float16) if want_emb else None
    Wn = F.normalize(model.W, dim=1).t()
    for s0 in range(0, len(tab), batch):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        with torch.autocast('cuda', dtype=torch.float16, enabled=AMP_EVAL):
            e = model.embed(mv.long(), cp.long(), nm[idx], co[idx])
        e = e.float()
        lg = model.scale * e @ Wn
        hit += (lg.argmax(1) == y[idx]).sum().item()
        nll += F.cross_entropy(lg, y[idx], reduction='sum').item()
        if want_emb:
            embs[idx.cpu()] = e.half().cpu()
    model.train()
    return hit / len(tab), nll / len(tab), embs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=float, default=4.0)
    ap.add_argument('--batch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--smooth', type=float, default=0.1)
    ap.add_argument('--d', type=int, default=256)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--lmax', type=int, default=256, help='moves of a game that are read (from the start)')
    ap.add_argument('--warmup', type=int, default=1500)
    ap.add_argument('--val-max', type=int, default=12000)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--ff', type=int, default=1024)
    ap.add_argument('--budget-h', type=float, default=0.0, help='wall hours for the whole script; the cosine is shortened to fit (0 = off)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'train.log'), 'a', encoding='utf8')
    T0 = time.time()
    T.log('args %s' % json.dumps(vars(a)), fh)
    torch.manual_seed(a.seed)
    device = torch.device('cuda')
    g, names = T.select(0.04, 2026, 5)                                   # the validation gallery and the CNN members' held-out games
    sp = oppid.split_players()
    assert (sp.reindex(names) == 'gallery').all(), 'a non-gallery player is a class'
    refd = os.path.join(ROOT, 'data', 'sid', 'sid_val_d20')
    if os.path.exists(os.path.join(refd, 'classes.txt')):
        ref = [l.strip() for l in open(os.path.join(refd, 'classes.txt')) if l.strip()]
        assert list(names) == ref, 'classes differ from sid_val_d20'
        refv = np.load(os.path.join(refd, 'val_gids.npy'))
        assert (np.sort(refv) == np.sort(g.loc[g['val'], 'gid'].to_numpy())).all(), 'held-out games differ from sid_val_d20'
        T.log('same classes and held-out games as sid_val_d20: checked', fh)
    tr = g[~g['val']].reset_index(drop=True)
    va_all = g[g['val']].reset_index(drop=True)
    va = va_all.sample(min(a.val_max, len(va_all)), random_state=a.seed).reset_index(drop=True)
    T.log('LEAK GUARD: classes %d, all gallery; train games %d, held-out games %d (same as sid_val_d20)' % (len(names), len(tr), len(va_all)), fh)
    np.save(os.path.join(a.out, 'val_gids.npy'), va_all['gid'].to_numpy(np.int64))
    with open(os.path.join(a.out, 'classes.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')
    packed = T.GpuPacked(C.Packed('train', os.path.join(ROOT, 'data')), device)
    model = SeqNet(len(names), d=a.d, layers=a.layers, heads=a.heads, ff=a.ff, lmax=a.lmax).to(device)
    amp = C.fast_settings(device)[0]
    global AMP_EVAL
    AMP_EVAL = amp
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    decay = [p for n_, p in model.named_parameters() if p.ndim >= 2 and n_ != 'W']
    other = [p for n_, p in model.named_parameters() if not (p.ndim >= 2 and n_ != 'W')]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': other, 'weight_decay': 0.0}], lr=a.lr)
    T.log('model %s | params %.2fM | fp16 %s' % (model.cfg, sum(p.numel() for p in model.parameters()) / 1e6, amp), fh)
    st, nm, co, lab = (torch.as_tensor(tr[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'cls'))
    N = len(tr)
    spe = N // a.batch
    total = int(a.epochs * spe)

    def lr_at(s):
        if s < a.warmup:
            return a.lr * (s + 1) / a.warmup
        return a.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - a.warmup) / max(1, total - a.warmup))))
    step, t_mark, run_loss, run_acc, run_n, history = 0, None, 0.0, 0.0, 0, []
    model.train()
    for epoch in range(1, int(math.ceil(a.epochs)) + 1):
        order = torch.as_tensor(np.random.default_rng([a.seed, epoch]).permutation(N), device=device)
        te = time.time()
        for b in range(spe):
            if step >= total or (a.max_steps and step >= a.max_steps):
                break
            idx = order[b * a.batch:(b + 1) * a.batch]
            mv, cp = packed.gather(st[idx], nm[idx])
            for gr in opt.param_groups:
                gr['lr'] = lr_at(step)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = model(mv.long(), cp.long(), nm[idx], co[idx])
            logits = logits.float()
            loss = F.cross_entropy(logits, lab[idx], label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.item()
            run_acc += (logits.detach().argmax(1) == lab[idx]).float().mean().item()
            run_n += 1
            step += 1
            if step == 50:
                torch.cuda.synchronize()
                t_mark = (time.time(), step)
            if step == 350 and a.budget_h > 0:               # fit the whole cosine into the wall budget
                torch.cuda.synchronize()
                rate = 300 / (time.time() - t_mark[0])
                left = a.budget_h * 3600 - (time.time() - T0) - 600          # 10 min for the evaluations and the dump
                fit_steps = step + int(0.93 * rate * left)
                if fit_steps < total:
                    T.log('BUDGET: %.2f steps/s, %.2f h left -> total steps %d instead of %d (%.2f epochs)' % (rate, left / 3600, fit_steps, total, fit_steps / spe), fh)
                    total = fit_steps
            if step % 200 == 0:
                torch.cuda.synchronize()
                rate = (step - t_mark[1]) / max(time.time() - t_mark[0], 1e-9)
                T.log('ep %d step %d/%d loss %.4f acc %.3f lr %.2e | %.0f games/s | eta %.1f h | mem %.2f GB' % (
                    epoch, step, total, run_loss / run_n, run_acc / run_n, lr_at(step), rate * a.batch,
                    (total - step) / max(rate, 1e-9) / 3600, torch.cuda.max_memory_allocated() / 2**30), fh)
                run_loss = run_acc = 0.0
                run_n = 0
        acc, nll, _ = run_eval(model, packed, va, device, a.batch)
        history.append(dict(epoch=epoch, step=step, val_acc=acc, val_nll=nll, minutes=(time.time() - T0) / 60))
        T.log('EPOCH %d (step %d): held-out games top-1 %.4f nll %.4f (uniform %.2f) | epoch %.1f min' % (
            epoch, step, acc, nll, math.log(len(names)), (time.time() - te) / 60), fh)
        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'epoch': epoch, 'step': step, 'history': history, 'args': vars(a)},
                   os.path.join(a.out, 'last.pth'))
        json.dump(history, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        if step >= total or (a.max_steps and step >= a.max_steps):
            break
    acc, nll, embs = run_eval(model, packed, va_all, device, a.batch, want_emb=True)
    np.save(os.path.join(a.out, 'emb_val.npy'), embs.numpy())
    np.save(os.path.join(a.out, 'W.npy'), F.normalize(model.W.detach(), dim=1).half().cpu().numpy())
    T.log('DONE: %d steps | all %d held-out games: top-1 %.4f nll %.4f | wall %.2f h' % (step, len(va_all), acc, nll, (time.time() - T0) / 3600), fh)
    fh.close()


if __name__ == '__main__':
    main()
