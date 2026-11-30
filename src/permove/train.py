"""rank-015 permove training. Run from Task2_Project/ (PC) or inside the Kaggle kernel:
    python -X utf8 src/permove/train.py --out RUN_DIR --budget-min 35 [--max-train-games 150000] [--bench 0]

Samples = (training game, own move t) drawn uniformly over all own moves of the training games (each own move
equally likely), a random one of the 8 board symmetries per sample. Boards are rebuilt on the GPU (board.py).
Loss = CE of the played move under the head of the game's true level  +  lam * CE of the rank head on the level.
The learning rate follows the elapsed training time (linear warm-up over the first 3 %, cosine to 1 % of peak),
so a run fills a wall-clock budget whatever the throughput. Monitoring uses a fixed set of positions from the
calibration players (train_v2 players held out of training): true-head CE, the true-head advantage (mean CE
under the other 9 heads minus CE under the true head; > 0 means generative level signal), top-1, and the rank
head's CE / accuracy.
Chained sessions (rank-028): --schedule-min T sets the LR horizon (cumulative train-min) while --budget-min B stops the
session when the cumulative training time reaches B; --resume RUN/state.pt continues a stopped session (model,
optimizer, scaler, step, seen, train time, history, best rank CE; new sampler seed). With either flag the run also
writes run/state.pt (each checkpoint and at the stop) and run/session.json; choice.json only once B >= T.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from board import Builder, NPLANES  # noqa: E402
from data import compact, load_train_table, own_positions, paths, sha256, split_gids  # noqa: E402
from model import PerMoveNet  # noqa: E402


def log(msg, fh=None):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    if fh is not None:
        fh.write(line + '\n')
        fh.flush()


def leak_guard(g, train_gids, calib_gids, src_dir, fh=None):
    """Training gids vs dev/holdout players: explicit intersection, plus evalkit.assert_no_leak when available."""
    tp = set(g.player_id.to_numpy()[train_gids])
    cp = set(g.player_id.to_numpy()[calib_gids])
    sp = g.groupby('player_id').split.first()
    devp = set(sp.index[sp == 'dev'])
    holp = set(sp.index[sp == 'holdout'])
    msg = ('leak guard: training games %d of %d players; calib games %d of %d players; '
           'train&dev %d, train&holdout %d, train&calib %d, calib&(dev|holdout) %d'
           % (len(train_gids), len(tp), len(calib_gids), len(cp), len(tp & devp), len(tp & holp), len(tp & cp),
              len(cp & (devp | holp))))
    log(msg, fh)
    assert not (tp & devp) and not (tp & holp) and not (tp & cp) and not (cp & (devp | holp))
    try:
        sys.path.insert(0, src_dir)
        import evalkit
        evalkit.assert_no_leak(train_gids, 'dev')
        evalkit.assert_no_leak(train_gids, 'holdout')
        evalkit.assert_no_leak(calib_gids, 'dev')
        assert set(train_gids) <= set(evalkit.train_gids())
        log('evalkit.assert_no_leak(train gids, dev/holdout) and (calib gids, dev): OK; train gids subset of '
            'evalkit.train_gids()', fh)
    except ImportError:
        log('evalkit not importable here; explicit guard above only', fh)


class Sampler:
    """Uniform over own moves of the given games; everything on the device."""

    def __init__(self, n_moves, colour, label, hd, start, device, seed):
        d = torch.device(device)
        cnt = (np.asarray(n_moves) - np.asarray(colour) + 1) // 2
        self.cum = torch.as_tensor(np.cumsum(cnt), dtype=torch.long, device=d)
        self.cnt = torch.as_tensor(cnt, dtype=torch.long, device=d)
        self.colour = torch.as_tensor(np.asarray(colour), dtype=torch.long, device=d)
        self.label = torch.as_tensor(np.asarray(label), dtype=torch.long, device=d)
        self.hd = torch.as_tensor(np.asarray(hd), dtype=torch.long, device=d)
        self.start = torch.as_tensor(np.asarray(start), dtype=torch.long, device=d)
        self.total = int(cnt.sum())
        self.gen = torch.Generator(device=d)
        self.gen.manual_seed(seed)
        self.dev = d

    def sample(self, B):
        u = torch.randint(0, self.total, (B,), device=self.dev, generator=self.gen)
        gi = torch.searchsorted(self.cum, u, right=True)
        off = u - (self.cum[gi] - self.cnt[gi])
        t = self.colour[gi] + 2 * off
        sym = torch.randint(0, 8, (B,), device=self.dev, generator=self.gen)
        return self.start[gi], t, self.colour[gi], sym, self.hd[gi], self.label[gi]


def lr_at(frac, peak, warm=0.03, floor=0.01):
    if frac < warm:
        return peak * max(frac / warm, 0.02)
    p = min((frac - warm) / (1 - warm), 1.0)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


@torch.no_grad()
def evaluate(model, builder, mon, use_hd, bs=512, amp=True):
    model.eval()
    st, t, c, hd, lab = mon
    tot = dict(n=0, ce_true=0.0, ce_other=0.0, top1=0.0, rce=0.0, racc=0.0, gacc=0.0)
    for i in range(0, len(t), bs):
        sl = slice(i, i + bs)
        x, label, legal = builder.build(st[sl], t[sl], c[sl], None, hd[sl] if use_hd else None)
        with torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda and amp):
            lp, rl, logp = model(x, label, legal, want_full=True)
        y = lab[sl]
        B = len(y)
        ce = -lp                                              # [B,10]
        ce_true = ce.gather(1, y[:, None]).squeeze(1)
        tot['ce_true'] += ce_true.sum().item()
        tot['ce_other'] += ((ce.sum(1) - ce_true) / 9).sum().item()
        top = logp.gather(1, y.view(B, 1, 1).expand(B, 1, logp.shape[2])).squeeze(1).argmax(1)
        tot['top1'] += (top == label).float().sum().item()
        tot['rce'] += F.cross_entropy(rl, y, reduction='sum').item()
        tot['racc'] += (rl.argmax(1) == y).float().sum().item()
        tot['gacc'] += (lp.argmax(1) == y).float().sum().item()
        tot['n'] += B
    n = tot.pop('n')
    out = {k: v / n for k, v in tot.items()}
    out['adv'] = out['ce_other'] - out['ce_true']
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument('--data-dir', default=None)
    ap.add_argument('--trial-dir', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--budget-min', type=float, default=30)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--ch', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--pch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.01)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--rank-dropout', type=float, default=0.0)
    ap.add_argument('--rank-ls', type=float, default=0.0, help='label smoothing of the rank-head CE')
    ap.add_argument('--max-train-games', type=int, default=0)
    ap.add_argument('--eval-every-min', type=float, default=5)
    ap.add_argument('--ckpt-every-min', type=float, default=30)
    ap.add_argument('--mon-positions', type=int, default=8192)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--use-hd', type=int, default=0)
    ap.add_argument('--hd-csv', default=None)
    ap.add_argument('--channels-last', type=int, default=0, help='NHWC; 4x slower in fp32 on the 1660 Ti')
    ap.add_argument('--amp', type=int, default=1, help='1: fp16 autocast (T4); 0: fp32 (GTX 16xx has no tensor cores)')
    ap.add_argument('--bench', type=int, default=0, help='>0: only time this many steps and exit')
    ap.add_argument('--schedule-min', type=float, default=None,
                    help='LR schedule horizon in cumulative train-min (default: --budget-min)')
    ap.add_argument('--resume', default='', help='state.pt of a stopped session (chained training)')
    a = ap.parse_args()
    assert a.bench or a.budget_min > 0, 'budget must be positive (a negative budget never ends)'
    sched_min = a.budget_min if a.schedule_min is None else a.schedule_min
    chained = a.schedule_min is not None or bool(a.resume)          # writes state.pt + session.json
    state = torch.load(a.resume, map_location='cpu', weights_only=False) if a.resume else None
    sessions = state['sessions'] if state else 0                    # sessions finished before this one
    P = paths(a.root)
    data_dir = a.data_dir or P['data']
    trial_dir = a.trial_dir or P['trial']
    if a.use_hd and not a.hd_csv:
        a.hd_csv = os.path.join(data_dir, 'train_hd.csv')
    world = int(os.environ.get('WORLD_SIZE', 1))
    rank = int(os.environ.get('RANK', 0))
    is0 = rank == 0
    if world > 1:                                   # torchrun --nproc_per_node=N (Kaggle: 2 x T4)
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP
        local = int(os.environ.get('LOCAL_RANK', 0))
        if a.device == 'cpu':                       # local test of the multi-process code path only (gloo, CPU)
            dist.init_process_group('gloo', init_method=os.environ.get('PM_DIST_INIT', 'env://'),
                                    rank=rank, world_size=world)   # Windows: PM_DIST_INIT=file:///... (no TCPStore)
            dev = torch.device('cpu')
        else:
            torch.cuda.set_device(local)
            dist.init_process_group('nccl')
            dev = torch.device('cuda', local)
    else:
        dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    fh = open(os.path.join(a.out, 'train.log'), 'a', encoding='utf-8') if is0 else None
    say = (lambda m: log(m, fh)) if is0 else (lambda m: None)
    say('args ' + json.dumps(vars(a)) + ' | world %d' % world)
    torch.manual_seed(a.seed)
    torch.backends.cudnn.benchmark = True
    if dev.type == 'cuda':
        say('gpu %s x %d, torch %s' % (torch.cuda.get_device_name(dev), world, torch.__version__))

    g = load_train_table(data_dir, a.hd_csv if a.use_hd else None)
    if is0:
        train_gids, calib_gids = split_gids(g, trial_dir)
        say('calib_players.csv sha256 %s' % sha256(os.path.join(trial_dir, 'calib_players.csv')))
        leak_guard(g, train_gids, calib_gids, os.path.join(a.root, 'src'), fh)
    if world > 1:
        dist.barrier()
    train_gids, calib_gids = split_gids(g, trial_dir)
    rng = np.random.default_rng(a.seed)
    if a.max_train_games and a.max_train_games < len(train_gids):
        train_gids = np.sort(rng.choice(train_gids, a.max_train_games, replace=False))
        say('pilot subset: %d training games' % len(train_gids))
    moves = np.load(os.path.join(data_dir, 'train_moves.npy'), mmap_mode='r')
    cap = np.load(os.path.join(data_dir, 'train_cap.npy'), mmap_mode='r')
    tg = g.iloc[train_gids]
    mv, cp, st = compact(moves, cap, tg.start.to_numpy(), tg.n_moves.to_numpy())
    builder = Builder(mv, cp, dev)
    del mv, cp
    sampler = Sampler(tg.n_moves.to_numpy(), tg.colour.to_numpy(), tg.label.to_numpy(), tg.hd.to_numpy(), st, dev,
                      a.seed + 1000 * rank + 100000 * sessions)
    say('training positions (own moves) %d in %d games' % (sampler.total, len(tg)))

    # fixed monitoring positions from the calibration players (no symmetry); rank 0 only
    if is0:
        cg = g.iloc[calib_gids]
        cmv, ccp, cst = compact(moves, cap, cg.start.to_numpy(), cg.n_moves.to_numpy())
        cbuilder = Builder(cmv, ccp, dev)
        gi, t = own_positions(cg.n_moves.to_numpy(), cg.colour.to_numpy())
        pick = np.sort(np.random.default_rng(1234).choice(len(t), min(a.mon_positions, len(t)), replace=False))
        gi, t = gi[pick], t[pick]
        T = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=dev)  # noqa: E731
        mon = (T(cst[gi]), T(t), T(cg.colour.to_numpy()[gi]), T(cg.hd.to_numpy()[gi]), T(cg.label.to_numpy()[gi]))
    del g, moves, cap

    model = PerMoveNet(NPLANES, ch=a.ch, blocks=a.blocks, pch=a.pch, rdrop=a.rank_dropout).to(dev)
    if a.channels_last:
        model = model.to(memory_format=torch.channels_last)
    net = DDP(model, device_ids=[dev.index] if dev.type == 'cuda' else None) if world > 1 else model
    nparam = sum(p.numel() for p in model.parameters())
    say('model %s, %.2fM params' % (json.dumps(model.cfg), nparam / 1e6))
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': no_decay, 'weight_decay': 0.0}],
                            lr=a.lr, betas=(0.9, 0.999))
    use_amp = dev.type == 'cuda' and bool(a.amp)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    budget = a.budget_min * 60
    sched = sched_min * 60
    hist = []
    step = 0
    seen = 0
    t_train = 0.0
    clock = torch.zeros(1, dtype=torch.float64, device=dev)
    last_eval = last_ckpt = time.time()
    run = dict(lg=0.0, lr_=0.0, n=0)
    t_log = time.time()

    def save(name):
        tmp = os.path.join(a.out, name + '.tmp')
        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'step': step, 'seen': seen,
                    'train_sec': t_train, 'args': vars(a), 'world': world}, tmp)
        os.replace(tmp, os.path.join(a.out, name))

    def save_state(complete):
        """Full state for --resume; session.json is written after state.pt, so it implies a complete state.pt."""
        tmp = os.path.join(a.out, 'state.pt.tmp')
        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'opt': opt.state_dict(),
                    'scaler': scaler.state_dict(), 'step': step, 'seen': seen, 'train_sec': t_train, 'hist': hist,
                    'best_rce': best_rce, 'best_step': best_step, 'sessions': sessions + 1,
                    'schedule_min': sched_min, 'lr_last': lr, 'args': vars(a), 'world': world}, tmp)
        os.replace(tmp, os.path.join(a.out, 'state.pt'))
        info = dict(complete=complete, step=step, seen=seen, train_min=t_train / 60, budget_min=a.budget_min,
                    schedule_min=sched_min, lr_last=lr, lr_next=lr_at(t_train / sched, a.lr), lr_peak=a.lr,
                    sessions=sessions + 1, world=world, amp=int(a.amp), channels_last=int(a.channels_last),
                    best_rce=best_rce, best_step=best_step, time=time.strftime('%Y-%m-%d %H:%M:%S'))
        json.dump(info, open(os.path.join(a.out, 'session.json'), 'w'), indent=1)
        return info

    best_rce = float('inf')
    best_step = -1
    if state:                                       # every rank restores; only rank 0 writes
        assert state['cfg'] == model.cfg, 'resume: model cfg %s != %s' % (state['cfg'], model.cfg)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        if use_amp and state['scaler']:             # empty when the previous session ran without fp16
            scaler.load_state_dict(state['scaler'])
        step, seen, t_train = state['step'], state['seen'], state['train_sec']
        hist, best_rce, best_step = state['hist'], state['best_rce'], state['best_step']
        prev_best = os.path.join(os.path.dirname(os.path.abspath(a.resume)), 'best.pt')
        if is0 and os.path.exists(prev_best) and \
                os.path.abspath(prev_best) != os.path.abspath(os.path.join(a.out, 'best.pt')):
            shutil.copy(prev_best, os.path.join(a.out, 'best.pt'))        # the choice rule may still pick it
        diff = {k: [v, vars(a)[k]] for k, v in state['args'].items()
                if k in ('batch', 'lr', 'wd', 'lam', 'max_train_games', 'seed', 'use_hd', 'amp') and v != vars(a)[k]}
        say('resumed %s: step %d, seen %d, train-min %.4f, sessions done %d; lr now %.6e (last lr of the previous '
            'session %.6e); schedule %.2f min (previous %.2f), budget %.2f min, world %d (previous %d)%s'
            % (a.resume, step, seen, t_train / 60, sessions, lr_at(t_train / sched, a.lr), state['lr_last'], sched_min,
               state['schedule_min'], a.budget_min, world, state['world'],
               ('; WARNING changed args ' + json.dumps(diff)) if diff else ''))
        if abs(state['schedule_min'] - sched_min) > 1e-6:
            say('WARNING: schedule horizon changed: the LR jumps at the resume')
    step0 = step
    lr = lr_at(t_train / sched, a.lr)
    if is0 and not a.bench:
        m = evaluate(model, cbuilder, mon, a.use_hd, amp=use_amp)
        say('eval step %d: ' % step + json.dumps({k: round(v, 4) for k, v in m.items()}))
    net.train()
    while True:
        if world > 1:                               # rank 0's training clock drives lr and the stop for all ranks
            clock.fill_(t_train)
            dist.broadcast(clock, 0)
            tnow = float(clock.item())
        else:
            tnow = t_train
        frac = tnow / sched
        if a.bench and step >= a.bench:
            break
        if not a.bench and tnow / budget >= 1.0:
            break
        lr = lr_at(frac, a.lr)
        for gr in opt.param_groups:
            gr['lr'] = lr
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.time()
        s0, t, c, sym, hd, y = sampler.sample(a.batch)
        x, label, legal = builder.build(s0, t, c, sym, hd if a.use_hd else None)
        if a.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            lp, rl = net(x, label, legal)
        lg = -lp.gather(1, y[:, None]).mean()
        lr_loss = F.cross_entropy(rl, y, label_smoothing=a.rank_ls)
        loss = lg + a.lam * lr_loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        run['lg'] += lg.detach()
        run['lr_'] += lr_loss.detach()
        run['n'] += 1
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        dt = time.time() - t0
        if step - step0 >= 5:               # skip cudnn autotune steps in the time budget
            t_train += dt
        step += 1
        seen += a.batch * world
        if step - step0 == 5 or step % 200 == 0 or (a.bench and step == a.bench):
            el = time.time() - t_log
            n = max(run['n'], 1)
            say('step %d seen %.2fM lr %.2e gen %.4f rank %.4f | %.0f pos/s (train time %.1f min of %.1f)'
                % (step, seen / 1e6, lr, float(run['lg']) / n, float(run['lr_']) / n, n * a.batch * world / el,
                   t_train / 60, a.budget_min))
            run = dict(lg=0.0, lr_=0.0, n=0)
            t_log = time.time()
        if is0 and not a.bench and time.time() - last_eval > a.eval_every_min * 60:
            m = evaluate(model, cbuilder, mon, a.use_hd, amp=use_amp)
            m.update(step=step, seen=seen, train_min=t_train / 60)
            hist.append(m)
            say('eval: ' + json.dumps({k: round(v, 4) for k, v in m.items()}))
            json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
            if m['rce'] < best_rce:                 # guard against late overfitting (calibration players only)
                best_rce, best_step = m['rce'], step
                save('best.pt')
            last_eval = time.time()
        if is0 and not a.bench and time.time() - last_ckpt > a.ckpt_every_min * 60:
            save('ckpt.pt')
            if chained:
                save_state(False)
            last_ckpt = time.time()
    if a.bench:
        say('bench done')
    elif is0:
        complete = a.budget_min >= sched_min        # False: an intermediate stop of a chained schedule
        m = evaluate(model, cbuilder, mon, a.use_hd, amp=use_amp)
        m.update(step=step, seen=seen, train_min=t_train / 60)
        hist.append(m)
        say(('final eval: ' if complete else 'session-stop eval (schedule not complete): ')
            + json.dumps({k: round(v, 4) for k, v in m.items()}))
        if not complete and m['rce'] < best_rce:    # a mid-schedule point counts like a periodic eval
            best_rce, best_step = m['rce'], step
            save('best.pt')
        save('model.pt')
        json.dump(hist, open(os.path.join(a.out, 'history.json'), 'w'), indent=1)
        if complete:
            # pre-registered rule: use the final model unless its calib rank CE is > 0.01 worse than the best eval's
            use = 'best.pt' if (os.path.exists(os.path.join(a.out, 'best.pt')) and m['rce'] > best_rce + 0.01)                 else 'model.pt'
            json.dump({'final_rce': m['rce'], 'best_rce': best_rce, 'best_step': best_step, 'use': use},
                      open(os.path.join(a.out, 'choice.json'), 'w'), indent=1)
            say('checkpoint choice: %s (final rce %.4f, best %.4f at step %d)' % (use, m['rce'], best_rce, best_step))
        if chained:
            say('session stop: ' + json.dumps(save_state(complete)))
        say('saved model.pt; %d steps, %.2fM samples, %.1f train-min' % (step, seen / 1e6, t_train / 60))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
