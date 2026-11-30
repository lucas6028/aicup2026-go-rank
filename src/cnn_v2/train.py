"""rank-013 cnn_v2 training (train_v2 players only).

    python -X utf8 src/cnn_v2/train.py --out runs/cnn_v2_pilot --player-frac 0.05 --budget-h 0.5 --max-epochs 6

- Training games: train_v2 players minus an internal-validation (ival) slice of `--ival-frac` players per level.
  ival picks the checkpoint (lowest per-game NLL) and is the only data a temperature may be fitted on.
- Leak guards (printed): no dev/holdout player and no dev/holdout move sequence (h64) in the training gids;
  evalkit.assert_no_leak on the same gids when src/evalkit.py is importable.
- Schedule: AdamW, linear warmup then cosine to 0. The total step count is fixed at step `--measure-at` from the
  measured speed, so that the whole cosine fits in `--budget-h` (training + per-epoch ival passes).
- Mixed precision (fp16 autocast + GradScaler), channels_last, random 8-fold symmetry per game.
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(msg, fh=None):
    line = '[%s] %s' % (time.strftime('%H:%M:%S'), msg)
    print(line, flush=True)
    if fh:
        fh.write(line + '\n')
        fh.flush()


def leak_guard(g, train_mask, fh):
    tr = g[train_mask]
    ev = g[g.split.isin(['dev', 'holdout'])]
    assert (tr.split == 'train_v2').all(), 'non-train_v2 game in the training set'
    p_overlap = set(tr.player_id) & set(ev.player_id)
    h_overlap = set(tr.h64) & set(ev.h64)
    log('LEAK GUARD: train games %d, players %d | dev+holdout players %d | player overlap %d | '
        'move-sequence (h64) overlap %d' % (len(tr), tr.player_id.nunique(), ev.player_id.nunique(),
                                            len(p_overlap), len(h_overlap)), fh)
    assert not p_overlap and not h_overlap, 'LEAK'
    try:
        import evalkit
        gids = tr.gid.to_numpy(np.int64)
        evalkit.assert_no_leak(gids, 'dev')
        evalkit.assert_no_leak(gids, 'holdout')
        log('LEAK GUARD: evalkit.assert_no_leak(train gids, dev) and (.., holdout) passed; train gids are a subset of '
            'evalkit.train_gids(): %s' % bool(np.isin(gids, evalkit.train_gids()).all()), fh)
        assert np.isin(gids, evalkit.train_gids()).all()
    except ImportError:
        log('LEAK GUARD: evalkit not importable here; own asserts above only', fh)


def evaluate(model, packed, tab, device, batch, dp):
    logp, _ = C.predict(model, packed, tab, device, syms=(0,), batch=batch, dp=dp)
    lab = tab['label'].to_numpy()
    m = C.game_metrics(logp, lab)
    m['player_score'], m['n_groups'] = C.player_score(logp, lab, (tab.player_id + tab.color).to_numpy())
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--data-dir', default=os.path.join(ROOT, 'data'), help='packed arrays + train_games.csv')
    ap.add_argument('--meta-dir', default=os.path.join(ROOT, 'data'), help='players_v2.csv, train_drop.csv')
    ap.add_argument('--hd-csv', default=None, help='gid,hd for training games; enables the HD plane')
    ap.add_argument('--player-frac', type=float, default=1.0, help='pilot: train on this share of players/level')
    ap.add_argument('--ival-frac', type=float, default=0.05)
    ap.add_argument('--ival-max-games', type=int, default=20000, help='cap on ival games scored per epoch')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--smooth', type=float, default=0.1, help='uniform label smoothing')
    ap.add_argument('--ch', type=int, default=256)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--warmup', type=int, default=600)
    ap.add_argument('--measure-at', type=int, default=300)
    ap.add_argument('--max-epochs', type=float, default=6.0)
    ap.add_argument('--budget-h', type=float, default=4.5, help='wall time for training + ival passes')
    ap.add_argument('--hard-stop-h', type=float, default=None, help='stop regardless (default budget*1.15)')
    ap.add_argument('--dp', type=int, default=1, help='1: nn.DataParallel over all visible GPUs when > 1')
    ap.add_argument('--exclude-csv', default=None, help='player_id csv kept out of training (added to ival)')
    ap.add_argument('--split-seed', type=int, default=2026,
                    help='seed of the ival split / pilot subset / ival sample (kept fixed across runs); '
                         '--seed only drives init and shuffling')
    ap.add_argument('--expect-train-gids', default=None, help='npy of gids: assert the training set is identical')
    ap.add_argument('--init-ckpt', default=None, help='warm start from this checkpoint (weights only)')
    ap.add_argument('--dry-run', action='store_true', help='CPU only: data selection + all guards, then exit')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'train.log'), 'a', encoding='utf8')
    T0 = time.time()
    log('args %s' % json.dumps(vars(a)), fh)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda')
    if not a.dry_run:
        log('device %s | torch %s' % (torch.cuda.get_device_name(0), torch.__version__), fh)

    g = C.load_train_table(a.meta_dir, a.data_dir, a.hd_csv)
    ival_players = C.split_ival(g, a.ival_frac, a.split_seed)
    excl = set()
    if a.exclude_csv:                  # e.g. permove's calibration players: no model may train on them
        import pandas as pd
        excl = set(pd.read_csv(a.exclude_csv, dtype={'player_id': str}).player_id)
        psplit = g.drop_duplicates('player_id').set_index('player_id').split
        assert psplit.reindex(sorted(excl)).eq('train_v2').all(), 'excluded players must be train_v2 players'
        log('EXCLUDE: %d players from %s join ival (%d overlap with the %d-player 5%% ival slice)' % (
            len(excl), a.exclude_csv, len(excl & ival_players), len(ival_players)), fh)
        ival_players = ival_players | excl
    tv = g.split == 'train_v2'
    if a.hd_csv:                       # Amendment A1: HD >= 2 records lack their handicap stones
        log('HD: train_v2 games by hd (0, 1, >=2): %s; HD>=2 games are left out of training and ival' % (
            g[tv].hd.clip(0, 2).value_counts().sort_index().to_dict()), fh)
        tv &= g.hd < 2
    is_ival = g.player_id.isin(ival_players)
    train_mask = tv & ~is_ival
    if a.player_frac < 1.0:
        keep = C.split_ival(g[train_mask], a.player_frac, a.split_seed + 1)
        train_mask &= g.player_id.isin(keep)
    leak_guard(g, train_mask, fh)
    tr = g[train_mask].reset_index(drop=True)
    if excl:
        n_bad = len(set(tr.player_id) & excl)
        log('EXCLUDE GUARD: %d of the %d excluded players have games among the %d training gids' % (
            n_bad, len(excl), len(tr)), fh)
        assert n_bad == 0, 'excluded players in training'
    if a.expect_train_gids:
        ref = np.load(a.expect_train_gids)
        same = len(ref) == len(tr) and np.array_equal(np.sort(ref), np.sort(tr.gid.to_numpy(np.int64)))
        log('SAME-SET GUARD: training gids identical to %s (%d gids): %s' % (a.expect_train_gids, len(ref), same), fh)
        assert same, 'training set differs from the reference run'
    iv = g[tv & is_ival]
    if len(iv) > a.ival_max_games:
        iv = iv.sample(a.ival_max_games, random_state=a.split_seed)
    iv = iv.reset_index(drop=True)
    assert not set(tr.player_id) & set(iv.player_id)
    log('train: %d games, %d players | ival: %d games of %d players (%d in the full slice) | HD plane: %s' % (
        len(tr), tr.player_id.nunique(), len(iv), iv.player_id.nunique(), len(ival_players), bool(a.hd_csv)), fh)
    log('train games per level: %s' % tr.groupby('level').size().reindex(C.LEVELS).to_dict(), fh)
    with open(os.path.join(a.out, 'ival_players.txt'), 'w') as f:
        f.write('\n'.join(sorted(ival_players)) + '\n')
    np.save(os.path.join(a.out, 'train_gids.npy'), tr.gid.to_numpy(np.int64))
    if a.dry_run:
        log('DRY RUN: selection and guards done; ival sample gids sha %s' % (
            __import__('hashlib').sha256(np.sort(iv.gid.to_numpy(np.int64)).tobytes()).hexdigest()[:16]), fh)
        return

    packed = C.Packed('train', a.data_dir)
    amp, cl = C.fast_settings(device)
    render = C.Renderer(device, half=amp, channels_last=cl)
    model = C.RankNet(ch=a.ch, blocks=a.blocks).to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    if a.init_ckpt:
        model.load_state_dict(torch.load(a.init_ckpt, map_location='cpu', weights_only=False)['model'])
        log('WARM START from %s' % a.init_ckpt, fh)
    net = C.maybe_dp(model, a.dp)      # forward through `net`; `model` holds the parameters / state_dict
    log('model %s | params %.2fM | fp16 autocast %s | channels_last %s | GPUs used %d' % (
        model.cfg, sum(p.numel() for p in model.parameters()) / 1e6, amp, cl,
        len(net.device_ids) if net is not model else 1), fh)
    opt = torch.optim.AdamW(C.param_groups(model, a.wd), lr=a.lr, betas=(0.9, 0.999))
    scaler = torch.amp.GradScaler('cuda', enabled=amp)

    st = tr.start.to_numpy(np.int64)
    nm = tr.n_moves.to_numpy(np.int64)
    co = tr.colour.to_numpy(np.int64)
    hd = tr.hd.to_numpy(np.int64)
    lab = tr.label.to_numpy(np.int64)
    N = len(tr)
    spe = N // a.batch                       # steps per epoch (drop_last)
    total = int(a.max_epochs * spe)          # provisional, fixed at measure_at
    hard_stop = (a.hard_stop_h or a.budget_h * 1.15) * 3600
    rng = np.random.default_rng(a.seed)

    def lr_at(step):
        if step < a.warmup:
            return a.lr * (step + 1) / a.warmup
        p = min(1.0, (step - a.warmup) / max(1, total - a.warmup))
        return a.lr * 0.5 * (1 + math.cos(math.pi * p))

    history, best = [], (float('inf'), -1)
    step, epoch, t_mark, t_eval = 0, 0, None, None
    run_loss = torch.zeros((), device=device)
    run_acc = torch.zeros((), device=device)
    run_n = 0
    t_train0 = time.time()
    stop = False
    while not stop:
        order = rng.permutation(N)
        epoch += 1
        te = time.time()
        model.train()                  # evaluate() leaves the model in eval mode (pilot bug, fixed 2026-11-09 10:15)
        for b in range(spe):
            if step >= total:
                break
            idx = order[b * a.batch:(b + 1) * a.batch]
            mv, cp = packed.gather(st[idx], nm[idx])
            mv_t = torch.from_numpy(mv).pin_memory().to(device, non_blocking=True)
            cp_t = torch.from_numpy(cp).pin_memory().to(device, non_blocking=True)
            meta = torch.from_numpy(np.stack([nm[idx], co[idx], hd[idx], lab[idx]])).pin_memory().to(device, non_blocking=True)
            sym = torch.randint(0, 8, (len(idx),), device=device)
            x = render(mv_t, cp_t, meta[0], meta[1], sym, meta[2])
            y = meta[3]
            for gr in opt.param_groups:
                gr['lr'] = lr_at(step)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                logits = net(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            run_loss += loss.detach()
            run_acc += (logits.detach().argmax(1) == y).float().mean()
            run_n += 1
            step += 1
            if step == 50:
                torch.cuda.synchronize()
                t_mark = time.time()
            if step == a.measure_at:
                torch.cuda.synchronize()
                rate = (a.measure_at - 50) / (time.time() - t_mark)          # steps / s
                # ival pass ~ forward only (about 1/3 of a training step per game) once per epoch
                eval_s = len(iv) / a.batch / (3 * rate)
                left = a.budget_h * 3600 - (time.time() - T0)
                per_epoch_s = spe / rate + eval_s
                fit_epochs = left / per_epoch_s + (step / spe)
                total = int(min(a.max_epochs, fit_epochs) * spe)
                log('SPEED %.2f steps/s = %.0f games/s | epoch %d steps = %.1f min (+ival %.1f min) | '
                    'max_mem %.2f GB | budget left %.2f h -> total steps %d = %.2f epochs' % (
                        rate, rate * a.batch, spe, spe / rate / 60, eval_s / 60,
                        torch.cuda.max_memory_allocated() / 2**30, left / 3600, total, total / spe), fh)
            if step % 200 == 0:
                log('ep %d step %d/%d loss %.4f acc %.3f lr %.2e scale %.0f | %.1f min' % (
                    epoch, step, total, (run_loss / run_n).item(), (run_acc / run_n).item(), lr_at(step),
                    scaler.get_scale(), (time.time() - T0) / 60), fh)
                run_loss.zero_()
                run_acc.zero_()
                run_n = 0
            if time.time() - T0 > hard_stop:
                log('HARD STOP at step %d (%.2f h)' % (step, (time.time() - T0) / 3600), fh)
                stop = True
                break
        done = step >= total or stop
        tv0 = time.time()
        m = evaluate(model, packed, iv, device, a.batch, a.dp)
        t_eval = time.time() - tv0
        m.update(epoch=epoch, step=step, frac_epoch=step / spe, minutes=(time.time() - T0) / 60,
                 epoch_minutes=(tv0 - te) / 60, eval_minutes=t_eval / 60, lr=lr_at(step))
        history.append(m)
        log('EPOCH %d (step %d = %.2f epochs): ival nll %.4f acc %.4f player_score %.4f (%d groups) | '
            'epoch %.1f min, ival %.1f min' % (epoch, step, step / spe, m['nll'], m['acc'], m['player_score'],
                                               m['n_groups'], m['epoch_minutes'], m['eval_minutes']), fh)
        ck = {'model': model.state_dict(), 'cfg': model.cfg, 'epoch': epoch, 'step': step, 'ival': m,
              'args': vars(a), 'use_hd': bool(a.hd_csv)}
        torch.save(ck, os.path.join(a.out, 'last.pth'))
        if m['nll'] < best[0]:
            best = (m['nll'], epoch)
            torch.save(ck, os.path.join(a.out, 'best.pth'))
            log('  new best ival nll -> best.pth', fh)
        with open(os.path.join(a.out, 'history.json'), 'w') as f:
            json.dump(history, f, indent=1)
        if done:
            break
    log('DONE: %d steps, %.2f epochs, best ival nll %.4f at epoch %d, train wall %.2f h, total %.2f h' % (
        step, step / spe, best[0], best[1], (time.time() - t_train0) / 3600, (time.time() - T0) / 3600), fh)
    fh.close()


if __name__ == '__main__':
    main()
