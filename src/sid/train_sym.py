"""rank-031 style encoder with board-symmetry augmentation that KEEPS the orientation cue.

    python -X utf8 src/sid/train_sym.py --out data/sid/<run> --init data/sid/<base run>/best.pth --epochs 5 --lr 3e-4 ...

rank-020's encoder (train.py) uses no symmetry augmentation, because a player's board orientation is an identity cue.
Here every training batch is drawn under one random board symmetry s (cnn_v2.common.Renderer already supports it) and the
trunk's feature map is turned BACK to the recorded orientation before the heads:

    t = trunk(stem(render(game, sym=s)));    t_canon[p] = t[perm_s[p]]    (perm_s = where the renderer drew point p)

so the position-aware head and the pooled features always see the game in its recorded orientation (the cue is kept
exactly), while the convolution filters see each game in 8 orientations (the regulariser). With s = 0 the model is
exactly train.py's StyleNet, so a train.py checkpoint can be fine-tuned (--init) and the state dict stays loadable by
sid/infer.py (cfg unchanged). Inference: one pass with s = 0, or the mean embedding over all 8 (infer_sym.py).

Everything else (classes, games, held-out split, leak guards, crop) is train.py's: no rank label is read, the excluded
parts never are classes and none of their games is an input.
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
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'cnn_v2'))
sys.path.insert(0, HERE)
import common as C  # noqa: E402
import oppid  # noqa: E402
from train import StyleNet, GpuPacked, select, log  # noqa: E402


class StyleNetSym(StyleNet):
    """StyleNet whose feature map can be turned back to the recorded orientation (perm: [361] long, or None for s = 0)."""

    def embed(self, x, perm=None):
        t = self.trunk(self.stem(x))
        if perm is not None:
            B, Ch = t.shape[0], t.shape[1]
            t = t.reshape(B, Ch, C.NPT)[:, :, perm].reshape(B, Ch, C.SIZE, C.SIZE)
        h = self.hconv(t)
        f = torch.cat([h.mean((2, 3)), h.amax((2, 3)), self.pconv(t).flatten(1)], 1).float()
        return F.normalize(self.bn(self.fc(self.drop(f))), dim=1)


def canon_perm(render, s):
    return render.perm[s][:C.NPT]


@torch.no_grad()
def evaluate(model, packed, tab, render, device, batch, syms=(0,)):
    """Held-out identity: top-1 and NLL with the mean embedding over `syms` (renormalised)."""
    model.eval()
    st, nm, co, hd, y = (torch.as_tensor(tab[c].to_numpy(np.int64), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    order = torch.argsort(nm, stable=True)
    hit = nll = 0.0
    for s0 in range(0, len(tab), batch):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        e = 0
        for s in syms:
            x = render(mv, cp, nm[idx], co[idx], torch.full((len(idx),), s, dtype=torch.long, device=device), hd[idx])
            with torch.autocast('cuda', dtype=torch.float16, enabled=render.half):
                e = e + model.embed(x, canon_perm(render, s) if s else None).float()
        lg = model.logits(F.normalize(e, dim=1)).float()
        yy = y[idx]
        hit += (lg.argmax(1) == yy).sum().item()
        nll += F.cross_entropy(lg, yy, reduction='sum').item()
    model.train()
    return hit / len(tab), nll / len(tab)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--init', default='', help='train.py / train_sym.py checkpoint to start from (same classes and games)')
    ap.add_argument('--epochs', type=float, default=5.0)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--smooth', type=float, default=0.1)
    ap.add_argument('--ch', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--emb', type=int, default=256)
    ap.add_argument('--scale', type=float, default=24.0)
    ap.add_argument('--warmup', type=int, default=400)
    ap.add_argument('--val-frac', type=float, default=0.04)
    ap.add_argument('--val-max', type=int, default=12000)
    ap.add_argument('--min-games', type=int, default=5)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--max-steps', type=int, default=0, help='smoke test: stop after this many steps')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--all-players', action='store_true', help='TEST SUBMISSION ONLY (as train.py)')
    ap.add_argument('--split-seed', type=int, default=-1)
    ap.add_argument('--crop', type=float, default=0.0)
    ap.add_argument('--exclude-parts', default='')
    ap.add_argument('--no-sym', action='store_true', help='control: s = 0 always (train.py behaviour)')
    ap.add_argument('--eval0', action='store_true', help='evaluate the initial model before training')
    ap.add_argument('--soft', default='',
                    help='self-training: teacher npz of sid/teacher.py (gid, cand, prob, mass, players). The anonymous side of '
                         'each listed pool-B game is added as a training example with the SOFT target prob over cand, weighted '
                         'by mass. Sides of held-out games and candidates that are not classes are dropped.')
    ap.add_argument('--soft-weight', type=float, default=1.0)
    ap.add_argument('--accum', type=int, default=1, help='push each batch through in this many chunks (gradient accumulation)')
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
        log('LEAVE-OUT MODE: parts %s are not classes and none of their games is an input; classes by part %s.' % (
            list(excl), sp.reindex(names).value_counts().to_dict()), fh)
    elif a.all_players:
        log('ALL-PLAYERS MODE (test submission only): classes by split %s. Never score calib / dev / holdout with this model.' % (
            sp.reindex(names).value_counts().to_dict()), fh)
    else:
        assert (sp.reindex(names) == 'gallery').all(), 'a non-gallery player is a class'
    tr = g[~g['val']].reset_index(drop=True)
    va = g[g['val']]
    if len(va) > a.val_max:
        va = va.sample(a.val_max, random_state=a.seed)
    va = va.reset_index(drop=True)
    log('LEAK GUARD: classes %d; train games %d, val games %d (of %d held out)' % (len(names), len(tr), len(va), int(g['val'].sum())), fh)
    train_gids = g.loc[~g['val'], 'gid'].to_numpy(np.int64)
    val_gids = g.loc[g['val'], 'gid'].to_numpy(np.int64)
    n_own = len(tr)
    soft = None
    if a.soft:
        z = np.load(a.soft, allow_pickle=False)
        full, _ = oppid.load_train()
        cls_of_name = {p: i for i, p in enumerate(names)}
        cls_of = np.array([cls_of_name.get(p, -1) for p in z['players']], np.int64)      # teacher player index -> class
        e = full.iloc[z['gid']]
        assert (e['gid'].to_numpy() == z['gid']).all() and (e['hd'] <= 1).all(), 'bad teacher rows'
        owner = e['player_id'].to_numpy()
        if excl:
            assert not sp.reindex(owner).isin(excl).any(), 'a self-training side comes from a game of a left-out player'
        elif not a.all_players:
            assert bool((sp.reindex(owner).to_numpy() == 'gallery').all()), 'a self-training side comes from a non-gallery file'
        cand = cls_of[z['cand']]                                                          # [M, 12] class or -1
        prob = np.where(cand >= 0, z['prob'], 0.0).astype(np.float64)
        left = prob.sum(1)
        own_cls = np.array([cls_of_name.get(p, -2) for p in owner], np.int64)
        assert not (cand == own_cls[:, None]).any(), 'a self-training side has its own owner as a candidate'
        ok = (left >= 0.5) & ~np.isin(z['gid'], val_gids)
        prob = prob[ok] / left[ok, None]
        e = e[ok]
        soft = dict(st=e['start'].to_numpy(np.int64), nm=e['n_moves'].to_numpy(np.int64), hd=e['hd'].to_numpy(np.int64),
                    co=(e['color'] == 'B').to_numpy().astype(np.int64),                   # the OPPONENT's colour: white (1) when the owner is black
                    cand=np.where(cand[ok] >= 0, cand[ok], 0), prob=prob.astype(np.float32), w=(z['mass'][ok] * left[ok]).astype(np.float32))
        log('SELF-TRAINING (soft): +%d anonymous sides (%.1f%% of the %d own games), mean weight %.3f, mean first-candidate prob %.3f, from %s' % (
            len(e), 100 * len(e) / n_own, n_own, soft['w'].mean(), soft['prob'].max(1).mean(), a.soft), fh)

    model = StyleNetSym(len(names), ch=a.ch, blocks=a.blocks, emb=a.emb, scale=a.scale)
    if a.init:
        ck0 = torch.load(a.init, map_location='cpu', weights_only=False)
        base = os.path.dirname(os.path.abspath(a.init))
        base_names = open(os.path.join(base, 'classes.txt')).read().split()
        assert base_names == list(names), '--init: the base run has different classes'
        assert (np.load(os.path.join(base, 'train_gids.npy')) == train_gids).all(), '--init: the base run trained on different games'
        assert (np.sort(np.load(os.path.join(base, 'val_gids.npy'))) == np.sort(val_gids)).all(), '--init: the base run held out different games'
        cfg0 = dict(ck0['cfg'])
        assert cfg0 == model.cfg, '--init: architecture differs: %s vs %s' % (cfg0, model.cfg)
        model.load_state_dict(ck0['model'])
        log('INIT from %s (epoch %s; same classes, training games and held-out games: checked)' % (a.init, ck0.get('epoch')), fh)
    np.save(os.path.join(a.out, 'train_gids.npy'), train_gids)
    np.save(os.path.join(a.out, 'val_gids.npy'), val_gids)
    with open(os.path.join(a.out, 'classes.txt'), 'w') as f:
        f.write('\n'.join(names) + '\n')

    packed = GpuPacked(C.Packed('train', os.path.join(ROOT, 'data')), device)
    amp, cl = C.fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    model = model.to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(C.param_groups(model, a.wd), lr=a.lr)
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    log('model %s | params %.2fM | fp16 %s | channels_last %s | symmetry augmentation %s' % (
        model.cfg, sum(p.numel() for p in model.parameters()) / 1e6, amp, cl, not a.no_sym), fh)

    st, nm, co, hd, lab = (torch.as_tensor(tr[c].to_numpy(np.int64).copy(), device=device) for c in ('start', 'n_moves', 'colour', 'hd', 'cls'))
    N = len(tr)
    if soft is not None:
        st, nm, co, hd = (torch.cat([x, torch.as_tensor(soft[k], device=device)]) for x, k in ((st, 'st'), (nm, 'nm'), (co, 'co'), (hd, 'hd')))
        lab = torch.cat([lab, torch.zeros(len(soft['st']), dtype=torch.long, device=device)])
        s_cand = torch.as_tensor(soft['cand'], device=device)
        s_prob = torch.as_tensor(soft['prob'], device=device)
        s_w = torch.as_tensor(soft['w'], device=device) * a.soft_weight
        N = n_own + len(soft['st'])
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

    if a.eval0 and epoch0 == 0:
        acc, nll = evaluate(model, packed, va, render, device, a.batch)
        log('EPOCH 0 (initial model): held-out games top-1 %.4f nll %.4f | s = 0' % (acc, nll), fh)

    gen = torch.Generator(device=device)
    gen.manual_seed(a.seed + 77)
    sym_rng = np.random.default_rng(a.seed + 99)
    run_loss = torch.zeros((), device=device)
    run_acc = torch.zeros((), device=device)
    run_n, t_mark = 0, None
    model.train()
    for epoch in range(epoch0 + 1, int(math.ceil(a.epochs)) + 1):
        order = torch.as_tensor(np.random.default_rng([a.seed, epoch]).permutation(N), device=device)
        te = time.time()
        for b in range(spe):
            if step >= total or (a.max_steps and step >= a.max_steps):
                break
            idx = order[b * a.batch:(b + 1) * a.batch]
            nb = nm[idx]
            if a.crop > 0:
                lo = torch.clamp(nb // 2, min=40).minimum(nb)
                cut = lo + (torch.rand(len(idx), device=device, generator=gen) * (nb - lo + 1).float()).long().minimum(nb - lo)
                nb = torch.where(torch.rand(len(idx), device=device, generator=gen) < a.crop, cut, nb)
            s = 0 if a.no_sym else int(sym_rng.integers(0, 8))
            for gr in opt.param_groups:
                gr['lr'] = lr_at(step)
            opt.zero_grad(set_to_none=True)
            # --accum K: the batch is pushed through in K chunks whose gradients add up (same optimiser step, same
            # schedule; only the batch-norm statistics see the chunk). For 6 GB cards that share memory with the desktop.
            for ch in torch.tensor_split(torch.arange(len(idx), device=device), a.accum):
                ci, nbc = idx[ch], nb[ch]
                mv_t, cp_t = packed.gather(st[ci], nbc)
                x = render(mv_t, cp_t, nbc, co[ci], torch.full((len(ci),), s, dtype=torch.long, device=device), hd[ci])
                y = lab[ci]
                with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                    logits = model.logits(model.embed(x, canon_perm(render, s) if s else None))
                if soft is None:
                    loss = F.cross_entropy(logits.float(), y, label_smoothing=a.smooth, reduction='sum') / len(idx)
                    hard = None
                else:
                    hard = ci < n_own
                    lgf = logits.float()
                    loss = F.cross_entropy(lgf[hard], y[hard], label_smoothing=a.smooth, reduction='sum')
                    if (~hard).any():
                        j = ci[~hard] - n_own
                        lp = F.log_softmax(lgf[~hard], 1).gather(1, s_cand[j])
                        loss = loss - (s_w[j][:, None] * s_prob[j] * lp).sum()
                    loss = loss / len(idx)
                scaler.scale(loss).backward()
                run_loss += loss.detach()
                acc_c = (logits.detach().argmax(1) == y).float().mean() if hard is None else (logits.detach()[hard].argmax(1) == y[hard]).float().mean()
                run_acc += acc_c * (len(ci) / len(idx))
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            run_n += 1
            step += 1
            if step % 250 == 0:
                torch.cuda.empty_cache()      # 6 GB cards: keep the allocator's cache from growing into shared (system) memory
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
        log('EPOCH %d (step %d): held-out games top-1 %.4f nll %.4f (uniform %.2f) | s = 0 | epoch %.1f min' % (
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
    if not a.max_steps or a.eval0:
        ck = torch.load(os.path.join(a.out, 'best.pth'), map_location='cpu', weights_only=False)
        model.load_state_dict(ck['model'])
        acc8, nll8 = evaluate(model, packed, va, render, device, a.batch, syms=tuple(range(8)))
        acc1, nll1 = evaluate(model, packed, va, render, device, a.batch)
        log('BEST checkpoint (epoch %d): held-out top-1 / nll with s = 0: %.4f / %.4f | mean embedding over 8 symmetries: %.4f / %.4f' % (
            ck['epoch'], acc1, nll1, acc8, nll8), fh)
        history.append(dict(best_epoch=ck['epoch'], val_acc=acc1, val_nll=nll1, val_acc_tta8=acc8, val_nll_tta8=nll8))
        with open(os.path.join(a.out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
    log('DONE: %d steps, best held-out nll %.4f, wall %.2f h' % (step, best, (time.time() - T0) / 3600), fh)
    fh.close()


if __name__ == '__main__':
    main()
