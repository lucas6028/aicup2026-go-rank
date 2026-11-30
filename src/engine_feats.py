"""rank-018: per-game engine move-quality features from a strong KataGo net (raw network, 1 visit).

For every game, a few windows of CONTIGUOUS positions are evaluated (position `t` = board after the first t moves).
Move t (made in position t, leading to position t+1) is scored when both positions are evaluated:
    point loss  = (scoreLead_t - scoreLead_{t+1}) from the mover's view   (>0 = the move gave points away)
    winrate loss = same with the winrate
Both colours are scored, so the features exist for the target colour ("own") and the other colour ("opp").
Also from the position-t policy: log prior of the played move and top-1 match.

Window design (seeded per gid, see windows()): NWIN windows of L+1 positions (L moves); window k starts at a
seeded uniform point in START_RANGE[k], windows never overlap, clipped to the game. Passes are not scored.

Modes (run from Task2_Project/):
  python src/engine_feats.py run   --split dev|holdout|calib|test [--shard i/n] --out F.npz   (needs KataGo)
  python src/engine_feats.py merge --split S --out data/engine/engine_S.npz  shard1.npz shard2.npz ...
  python src/engine_feats.py selftest                                                         (no KataGo)
Environment (Kaggle): ENGINE_DATA (folder with packed moves + csv), ENGINE_KATAGO, ENGINE_MODEL, ENGINE_CFG.

Output npz: gid int64 [N], feat float32 [N, 20], feat_names [20], and the raw arrays that feat is computed from:
turns int16 [N,P] (-1 pad), score float32 [N,P] (black lead), wr float32 [N,P] (black winrate),
logp float32 [N,P] (log policy prob of the move played at that turn, nan if none), top1 int8 [N,P], hd int16 [N],
color (target colour, 'B'/'W') [N].
feat = own[10] + opp[10]; per role: loss_mean, loss_median, frac_gt1, frac_gt3, frac_gt6, frac_gt12, wrloss_mean,
logprior_mean, top1_rate, n_scored  (losses clipped at 0 per move).
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJ, 'src'))
from go_data import DATA as _DATA, GameStore   # noqa: E402

DATA = os.environ.get('ENGINE_DATA', _DATA)
KATAGO = os.environ.get('ENGINE_KATAGO', 'katago')
MODEL = os.environ.get('ENGINE_MODEL', '')
CFG = os.environ.get('ENGINE_CFG', '')
GTP_COLS = 'ABCDEFGHJKLMNOPQRST'
KOMI = {0: 7.5, 1: 0.0}          # as humansl (rank-014): HD[0] 7.5, HD[1] no komi; >=2 (train only) 0.0
SRC_ID = {'train': 1, 'test': 2}
L = 40                           # moves per window (L+1 positions)
START_RANGE = [(20, 40), (100, 130)]
NWIN = len(START_RANGE)
P = NWIN * (L + 1)
THRESH = [1, 3, 6, 12]
ROLE_NAMES = ['loss_mean', 'loss_median', 'frac_gt1', 'frac_gt3', 'frac_gt6', 'frac_gt12', 'wrloss_mean',
              'logprior_mean', 'top1_rate', 'n_scored']
FEAT_NAMES = ['own_' + n for n in ROLE_NAMES] + ['opp_' + n for n in ROLE_NAMES]


def gtp(pt):
    return 'pass' if pt == 361 else '%s%d' % (GTP_COLS[pt % 19], 19 - pt // 19)


def windows(gid, n, source, seed=0):
    """Sorted array of the evaluated turn numbers (positions) of one game, <= P of them, all in [0, n]."""
    rng = np.random.default_rng([seed, SRC_ID[source], int(gid), 7])
    turns, prev_end = [], 0
    for lo, hi in START_RANGE:
        s = int(rng.integers(lo, hi + 1))      # drawn always, so the first window does not depend on the game length
        s = max(s, prev_end)                   # no overlap with the previous window
        s = min(s, n - L) if n - L >= prev_end else s
        e = min(s + L, n)
        if s >= e:
            continue
        turns.extend(range(s, e + 1))
        prev_end = e + 1
    return np.array(sorted(set(turns)), np.int16)


def load_jobs(split, pools=None, calib=None):
    """-> source, DataFrame(gid, start, n_moves, color, hd)."""
    if split == 'test':
        g = pd.read_csv(os.path.join(DATA, 'test_games.csv'))
        return 'test', g[['gid', 'start', 'n_moves', 'color', 'hd']].reset_index(drop=True)
    g = pd.read_csv(os.path.join(DATA, 'train_games.csv'))
    if split == 'calib':
        sel = pd.read_csv(calib or os.path.join(DATA, 'calib_pool.csv'))
        gids = np.unique(sel['gid'].to_numpy(np.int64))
    else:
        po = pd.read_csv(pools or os.path.join(DATA, 'pools_v2.csv'))
        po = po[po['split'] == split]
        gids = np.unique([int(x) for c in po['core'].dropna().astype(str) for x in c.split(';') if x])
    g = g.set_index('gid').loc[gids].reset_index()
    hd = pd.read_csv(os.path.join(DATA, 'train_hd.csv')).set_index('gid')['hd']
    g['hd'] = g['gid'].map(hd)
    assert g['hd'].notna().all() and (g['hd'] >= 0).all()
    return 'train', g[['gid', 'start', 'n_moves', 'color', 'hd']].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- features
def role_feat(par, turns, score, wr, logp, top1, moves):
    """One role's feature block [N, 10]. par[N] = parity (0 black/even moves, 1 white/odd) of the role's moves.
    moves: list of per-game move arrays (to skip passes)."""
    n = len(turns)
    out = np.full((n, 10), np.nan, np.float32)
    for i in range(n):
        tt = turns[i].astype(np.int64)
        ok = tt >= 0
        tt, sc, w = tt[ok], score[i][ok], wr[i][ok]
        lp, t1 = logp[i][ok], top1[i][ok]
        # positions t and t+1 both present
        nxt = np.full(len(tt), -1)
        pos = {int(t): j for j, t in enumerate(tt)}
        for j, t in enumerate(tt):
            nxt[j] = pos.get(int(t) + 1, -1)
        sel = np.array([(nxt[j] >= 0 and tt[j] % 2 == par[i] and tt[j] < len(moves[i]) and moves[i][tt[j]] != 361)
                        for j in range(len(tt))], bool)
        if not sel.any():
            out[i, 9] = 0
            continue
        j = np.nonzero(sel)[0]
        sgn = 1.0 if par[i] == 0 else -1.0            # black wants a high black lead, white a low one
        loss = np.clip(sgn * (sc[j] - sc[nxt[j]]), 0, None)
        wl = np.clip(sgn * (w[j] - w[nxt[j]]), 0, None)
        out[i, 0] = loss.mean()
        out[i, 1] = np.median(loss)
        for k, th in enumerate(THRESH):
            out[i, 2 + k] = (loss > th).mean()
        out[i, 6] = wl.mean()
        out[i, 7] = np.nanmean(np.clip(lp[j], -20, 0)) if np.isfinite(lp[j]).any() else np.nan
        out[i, 8] = np.nanmean(np.where(t1[j] >= 0, t1[j], np.nan)) if (t1[j] >= 0).any() else np.nan
        out[i, 9] = len(j)
    return out


def build_feat(color, turns, score, wr, logp, top1, moves):
    mine = np.array([0 if c == 'B' else 1 for c in color])
    own = role_feat(mine, turns, score, wr, logp, top1, moves)
    opp = role_feat(1 - mine, turns, score, wr, logp, top1, moves)
    return np.concatenate([own, opp], 1).astype(np.float32)


# ----------------------------------------------------------------------------------------------- engine
class Fail(RuntimeError):
    pass


VISITS = 1                       # rank-018 run: 1 (raw network). --visits overrides (A11 pilot only)


def make_query(qid, mv, turns, komi):
    last = int(max(turns))
    return json.dumps({
        'id': qid, 'moves': [['B' if i % 2 == 0 else 'W', gtp(int(p))] for i, p in enumerate(mv[:last])],
        'initialStones': [], 'initialPlayer': 'B', 'rules': 'chinese', 'komi': komi,
        'boardXSize': 19, 'boardYSize': 19, 'analyzeTurns': [int(t) for t in turns], 'maxVisits': VISITS,
        'includePolicy': True})


def run_chunk(chunk, komis, mvs, turns_l, slot, score, wr, logp, top1, state, log_path, stall_s, max_q=48):
    stderr_log = open(log_path, 'a', encoding='utf-8')
    proc = subprocess.Popen([KATAGO, 'analysis', '-config', CFG, '-model', MODEL],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_log,
                            cwd=os.path.dirname(CFG) or None, text=True, encoding='utf-8', bufsize=1)
    remaining, lock = {}, threading.Lock()
    free = threading.Semaphore(max_q)
    err = []

    def reader():
        try:
            for line in proc.stdout:
                r = json.loads(line)
                if 'error' in r or 'warning' in r:
                    if 'error' in r:
                        raise Fail('KataGo error: %s' % line[:300])
                    state['warnings'] += 1
                    continue
                g = int(r['id'])
                t = r['turnNumber']
                i = slot[g][t]
                ri = r['rootInfo']
                score[g, i] = ri['scoreLead']
                wr[g, i] = ri['winrate']
                if t < len(mvs[g]) and mvs[g][t] != 361:
                    pol = r['policy']
                    pt = int(mvs[g][t])
                    p = pol[pt]
                    logp[g, i] = np.log(p) if p > 0 else -20.0
                    top1[g, i] = int(np.argmax(pol) == pt)
                with lock:
                    state['done'] += 1
                    state['last'] = time.time()
                    remaining[r['id']] -= 1
                    fin = remaining[r['id']] == 0
                    if fin:
                        remaining.pop(r['id'])
                if fin:
                    free.release()
        except BaseException as e:      # noqa: BLE001
            err.append(e)

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    state['last'] = time.time()

    def check():
        if err:
            raise Fail('reader failed: %r' % (err[0],))
        if time.time() - state['last'] > stall_s:
            raise Fail('no KataGo output for %d s' % stall_s)

    try:
        for g in chunk:
            while not free.acquire(timeout=1.0):
                check()
                if proc.poll() is not None:
                    raise Fail('KataGo exited early (code %s)' % proc.returncode)
            with lock:
                remaining['%d' % g] = len(turns_l[g])
            proc.stdin.write(make_query('%d' % g, mvs[g], turns_l[g], komis[g]) + '\n')
        proc.stdin.flush()
        while True:
            with lock:
                if not remaining:
                    break
            check()
            if not th.is_alive():
                raise Fail('KataGo output ended with %d queries open' % len(remaining))
            time.sleep(0.2)
        check()
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        stderr_log.close()


def gate(color, turns, score, wr, logp, top1, moves, done_mask, tag):
    """Cheap sanity on the games finished so far: both colours lose points on average, mapping gives sensible top-1."""
    idx = np.nonzero(done_mask)[0]
    f = build_feat([color[i] for i in idx], turns[idx], score[idx], wr[idx], logp[idx], top1[idx], [moves[i] for i in idx])
    res = {'n_games': len(idx), 'own_loss': float(np.nanmean(f[:, 0])), 'opp_loss': float(np.nanmean(f[:, 10])),
           'own_top1': float(np.nanmean(f[:, 8])), 'opp_top1': float(np.nanmean(f[:, 18])),
           'own_n': float(np.nanmean(f[:, 9]))}
    # black-view lead change per black / white move, mean (before clipping): black should be <0, white >0
    d_b, d_w = [], []
    for i in idx[:300]:
        tt = turns[i]
        pos = {int(t): j for j, t in enumerate(tt) if t >= 0}
        for t, j in pos.items():
            if t + 1 in pos and t < len(moves[i]) and moves[i][t] != 361:
                (d_b if t % 2 == 0 else d_w).append(score[i][pos[t + 1]] - score[i][j])
    res['mean_black_view_change_black_moves'] = float(np.mean(d_b))
    res['mean_black_view_change_white_moves'] = float(np.mean(d_w))
    print('GATE', tag, json.dumps(res), flush=True)
    return (res['own_loss'] > 0 and res['opp_loss'] > 0 and res['mean_black_view_change_black_moves'] < 0
            < res['mean_black_view_change_white_moves'] and res['own_top1'] > 0.15)


def cmd_run(args):
    global VISITS
    VISITS = args.visits
    source, g = load_jobs(args.split, args.pools, args.calib)
    if args.limit:
        g = g.iloc[:args.limit]
    out = args.out
    if args.shard:
        si, sn = map(int, args.shard.split('/'))
        g = g.iloc[si::sn]
        out = out.replace('.npz', '_s%dof%d.npz' % (si, sn))
    g = g.reset_index(drop=True)
    store = GameStore(source, DATA)
    n = len(g)
    komis = [KOMI.get(int(h), 0.0) for h in g['hd']]
    mvs = [np.asarray(store.moves[int(s):int(s) + int(m)]) for s, m in zip(g['start'], g['n_moves'])]
    turns_l = [windows(gid, len(m), source, args.seed) for gid, m in zip(g['gid'], mvs)]
    turns = np.full((n, P), -1, np.int16)
    slot = []
    for i, t in enumerate(turns_l):
        turns[i, :len(t)] = t
        slot.append({int(x): j for j, x in enumerate(t)})
    score = np.full((n, P), np.nan, np.float32)
    wr = np.full((n, P), np.nan, np.float32)
    logp = np.full((n, P), np.nan, np.float32)
    top1 = np.full((n, P), -1, np.int8)
    color = g['color'].tolist()
    print('%s/%s: %d games, %d evals' % (source, args.split, n, sum(len(t) for t in turns_l)), flush=True)
    order = np.random.default_rng(12345).permutation(n)
    chunks, cur, ev = [], [], 0
    for i in order:
        cur.append(int(i))
        ev += len(turns_l[i])
        if ev >= args.chunk_evals:
            chunks.append(cur)
            cur, ev = [], 0
    if cur:
        chunks.append(cur)
    state = {'done': 0, 'last': time.time(), 'warnings': 0}
    done = np.zeros(n, bool)
    shrunk = False
    partial = out.replace('.npz', '.partial.npz')
    if os.path.exists(partial):                      # resume after a stop (same job only)
        pz = np.load(partial)
        assert (pz['gid'] == g['gid'].to_numpy()).all() and (pz['turns'] == turns).all() and int(pz['visits']) == VISITS
        score[:], wr[:], logp[:], top1[:], done[:] = pz['score'], pz['wr'], pz['logp'], pz['top1'], pz['done']
        chunks = [[i for i in c if not done[i]] for c in chunks]
        chunks = [c for c in chunks if c]
        print('resumed: %d of %d games done' % (done.sum(), n), flush=True)
    n_ev = sum(len(turns_l[i]) for c in chunks for i in c)
    if args.assume_eps:
        print('ESTIMATE: %d positions left, %d chunks, at %.0f evals/s = %.2f h wall' % (n_ev, len(chunks), args.assume_eps, n_ev / args.assume_eps / 3600), flush=True)
    t0 = time.time()
    for ci, chunk in enumerate(chunks):
        t1_, d0 = time.time(), state['done']
        run_chunk(chunk, komis, mvs, turns_l, slot, score, wr, logp, top1, state,
                  os.path.splitext(out)[0] + '_katago.log', args.stall_s)
        done[chunk] = True
        print('chunk %d/%d: %d evals in %.0f s = %.0f evals/s; total %.0f s'
              % (ci + 1, len(chunks), state['done'] - d0, time.time() - t1_,
                 (state['done'] - d0) / max(time.time() - t1_, 1e-9), time.time() - t0), flush=True)
        eps = (state['done'] - d0) / max(time.time() - t1_, 1e-9)
        np.savez(partial, gid=g['gid'].to_numpy(np.int64), turns=turns, score=score, wr=wr, logp=logp, top1=top1,
                 hd=g['hd'].to_numpy(np.int16), color=np.array(color), done=done, visits=np.int64(VISITS))
        if ci == 0 and args.abort_eps and eps < args.abort_eps:
            print('SPEED GUARD ABORT: %.1f evals/s < %.1f (no shrinking); partial kept' % (eps, args.abort_eps), flush=True)
            sys.exit(5)
        if ci == 0 and args.min_eps and eps < args.min_eps and ci + 1 < len(chunks):
            # too slow for the budget: drop the second window of every game not yet done (recorded in the npz)
            print('SPEED GUARD: %.0f evals/s < %.0f -> second window dropped for the remaining games' % (eps, args.min_eps), flush=True)
            shrunk = True
            for gi in range(n):
                if not done[gi]:
                    keep = turns_l[gi][:L + 1]
                    turns_l[gi] = keep
                    turns[gi, :] = -1
                    turns[gi, :len(keep)] = keep
        if ci == 0 and args.gate:
            if not gate(color, turns, score, wr, logp, top1, mvs, done, args.split):
                print('GATE FAILED', flush=True)
                sys.exit(3)
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes and ci + 1 < len(chunks):
            print('TIME BUDGET reached after chunk %d/%d; partial saved, %d/%d games done' % (ci + 1, len(chunks), done.sum(), n), flush=True)
            sys.exit(4)
    assert done.all() and np.isfinite(score[turns >= 0]).all()
    feat = build_feat(color, turns, score, wr, logp, top1, mvs)
    np.savez(out, gid=g['gid'].to_numpy(np.int64), feat=feat, feat_names=np.array(FEAT_NAMES), turns=turns,
             score=score, wr=wr, logp=logp, top1=top1, hd=g['hd'].to_numpy(np.int16), color=np.array(color),
             seconds=np.float32(time.time() - t0), n_evals=np.int64(state['done']), shrunk=np.bool_(shrunk), visits=np.int64(VISITS))
    gate(color, turns, score, wr, logp, top1, mvs, done, args.split + '-final')
    print('wrote', out, 'warnings', state['warnings'], flush=True)


def moves_table(color, turns, score, wr, logp, top1, moves):
    """Flat per-move table over all scored moves of both colours.
    -> dict of arrays: row (index into the split's gid order), move (move index in the game), own (1 = target colour),
    ploss / wrloss (signed from the mover's view, NOT clipped; >0 = move lost points), logp (played move), top1."""
    rows, mv_i, own, pl, wl, lp_, t1_ = [], [], [], [], [], [], []
    for i in range(len(turns)):
        tt = turns[i]
        pos = {int(t): j for j, t in enumerate(tt) if t >= 0}
        mine = 0 if color[i] == 'B' else 1
        for t, j in sorted(pos.items()):
            if t + 1 in pos and t < len(moves[i]) and moves[i][t] != 361:
                sgn = 1.0 if t % 2 == 0 else -1.0
                k = pos[t + 1]
                rows.append(i); mv_i.append(t); own.append(int(t % 2 == mine))
                pl.append(sgn * (score[i][j] - score[i][k])); wl.append(sgn * (wr[i][j] - wr[i][k]))
                lp_.append(logp[i][j]); t1_.append(top1[i][j])
    return dict(row=np.array(rows, np.int32), move=np.array(mv_i, np.int16), own=np.array(own, np.int8),
                ploss=np.array(pl, np.float32), wrloss=np.array(wl, np.float32), logp=np.array(lp_, np.float32),
                top1=np.array(t1_, np.int8))


def cmd_merge(args):
    parts = [np.load(f) for f in args.files]
    keys = ['gid', 'feat', 'turns', 'score', 'wr', 'logp', 'top1', 'hd', 'color']
    if any('done' in p.files for p in parts):                    # .partial.npz inputs: keep finished games only
        assert args.allow_partial, 'partial input needs --allow-partial'
        fixed = []
        for p in parts:
            d = {k: p[k] for k in p.files}
            if 'done' in d:
                m = d['done']
                src_g = {k: d[k][m] for k in ('gid', 'turns', 'score', 'wr', 'logp', 'top1', 'hd', 'color')}
                st_ = GameStore(load_jobs(args.split, args.pools, args.calib)[0], DATA)
                _, gg = load_jobs(args.split, args.pools, args.calib)
                gg = gg.set_index('gid').loc[src_g['gid']].reset_index()
                mv_ = [np.asarray(st_.moves[int(a):int(a) + int(b)]) for a, b in zip(gg['start'], gg['n_moves'])]
                src_g['feat'] = build_feat(src_g['color'].tolist(), src_g['turns'], src_g['score'], src_g['wr'], src_g['logp'], src_g['top1'], mv_)
                src_g.update(seconds=np.float32(0), n_evals=np.int64(0), shrunk=np.bool_(False))
                d = src_g
            fixed.append(d)
        parts = [type('P', (dict,), {'files': list(d.keys())})(d) for d in fixed]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    source, g = load_jobs(args.split, args.pools, args.calib)
    order = pd.Series(np.arange(len(g)), index=g['gid'])
    idx = np.argsort(order.loc[cat['gid']].to_numpy())
    if args.allow_partial:
        g = g.set_index('gid').loc[np.sort(cat['gid'])].reset_index()    # partial: only the finished games
        order = pd.Series(np.arange(len(g)), index=g['gid'])
        idx = np.argsort(order.loc[cat['gid']].to_numpy())
    assert len(set(cat['gid'])) == len(cat['gid']) == len(g), 'merge does not cover the split exactly once'
    cat = {k: v[idx] for k, v in cat.items()}
    assert (cat['gid'] == g['gid'].to_numpy()).all()
    vs = {int(p['visits']) if 'visits' in p.files else 1 for p in parts}      # shards written before --visits existed are 1-visit
    assert len(vs) == 1, 'shards differ in visits: %s' % vs
    vis = vs.pop()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez(args.out, feat_names=np.array(FEAT_NAMES), seconds=np.float32(sum(float(p['seconds']) for p in parts)),
             n_evals=np.int64(sum(int(p['n_evals']) for p in parts)), shrunk=np.bool_(any(bool(p['shrunk']) for p in parts)),
             visits=np.int64(vis), **cat)
    print('wrote', args.out, cat['feat'].shape, 'nan share', float(np.isnan(cat['feat']).mean()))
    store = GameStore(source, DATA)
    mvs = [np.asarray(store.moves[int(a):int(a) + int(b)]) for a, b in zip(g['start'], g['n_moves'])]
    tab = moves_table(cat['color'].tolist(), cat['turns'], cat['score'], cat['wr'], cat['logp'], cat['top1'], mvs)
    mp = args.out.replace('.npz', '_moves.npz')
    np.savez_compressed(mp, gid=cat['gid'], **tab)
    print('wrote', mp, len(tab['row']), 'scored moves')


def selftest():
    # window design: shape, bounds, no overlap, reproducible, clipped for short games
    for n in (100, 130, 170, 222, 400):
        for gid in range(200):
            t = windows(gid, n, 'train')
            assert len(t) <= P and t.min() >= 0 and t.max() <= n and (np.diff(t) > 0).all()
            assert (t == windows(gid, n, 'train')).all()
    t = windows(5, 222, 'train')
    assert len(t) == P, len(t)
    # feature maths on a synthetic game: black loses 2 points on move 0, white loses 5 on move 1
    # black lead: 0 -> -2 -> +3 -> 3 (pos 0..3)
    turns = np.full((1, P), -1, np.int16)
    turns[0, :4] = [0, 1, 2, 3]
    sc = np.full((1, P), np.nan, np.float32)
    sc[0, :4] = [0, -2, 3, 3]
    wr = np.full((1, P), np.nan, np.float32)
    wr[0, :4] = [0.5, 0.4, 0.6, 0.6]
    lp = np.full((1, P), np.nan, np.float32)
    lp[0, :3] = [-1.0, -2.0, -3.0]
    t1 = np.full((1, P), -1, np.int8)
    t1[0, :3] = [1, 0, 1]
    mv = [np.array([1, 2, 3, 4], np.int16)]
    f = build_feat(['B'], turns, sc, wr, lp, t1, mv)[0]
    own = dict(zip(ROLE_NAMES, f[:10]))
    opp = dict(zip(ROLE_NAMES, f[10:]))
    # black moves 0 and 2: loss0 = 0-(-2)=2, loss2 = 3-3=0 -> mean 1, frac>1 = 0.5
    assert own['n_scored'] == 2 and abs(own['loss_mean'] - 1.0) < 1e-6 and abs(own['frac_gt1'] - 0.5) < 1e-6
    # white move 1: black lead went -2 -> +3 = white lost 5
    assert opp['n_scored'] == 1 and abs(opp['loss_mean'] - 5.0) < 1e-6 and opp['frac_gt3'] == 1.0 and opp['frac_gt6'] == 0
    assert abs(opp['wrloss_mean'] - 0.2) < 1e-6 and abs(own['wrloss_mean'] - 0.05) < 1e-6
    assert abs(own['logprior_mean'] - (-2.0)) < 1e-6 and own['top1_rate'] == 1.0
    f2 = build_feat(['W'], turns, sc, wr, lp, t1, mv)[0]
    assert np.allclose(f2[:10], f[10:], equal_nan=True) and np.allclose(f2[10:], f[:10], equal_nan=True)
    tab = moves_table(['B'], turns, sc, wr, lp, t1, mv)
    assert list(tab['move']) == [0, 1, 2] and list(tab['own']) == [1, 0, 1]
    assert np.allclose(tab['ploss'], [2, 5, 0]) and np.allclose(tab['wrloss'], [0.1, 0.2, 0.0], atol=1e-6)
    # query: GTP mapping agrees with humansl_feats.gtp
    assert gtp(0) == 'A19' and gtp(18) == 'T19' and gtp(18 * 19) == 'A1' and gtp(361) == 'pass'
    print('selftest PASS')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--split', required=True, choices=['dev', 'holdout', 'calib', 'test'])
    r.add_argument('--pools')
    r.add_argument('--calib')
    r.add_argument('--out', required=True)
    r.add_argument('--shard', default='')
    r.add_argument('--limit', type=int, default=0)
    r.add_argument('--seed', type=int, default=0)
    r.add_argument('--chunk-evals', type=int, default=150000)
    r.add_argument('--stall-s', type=int, default=300)
    r.add_argument('--gate', action='store_true')
    r.add_argument('--visits', type=int, default=1, help='maxVisits per position (default 1 = raw net, the rank-018 run)')
    r.add_argument('--min-eps', type=float, default=350, help='evals/s of the first chunk below which window 2 is dropped (0 = never shrink)')
    r.add_argument('--abort-eps', type=float, default=0, help='if > 0: ABORT (exit 5, nothing shrunk) when the first chunk runs below this evals/s')
    r.add_argument('--max-minutes', type=float, default=0, help='if > 0: after the chunk that passes this wall time, save the partial file and exit 4')
    r.add_argument('--assume-eps', type=float, default=0, help='print a wall-time estimate at this evals/s at startup')
    m = sub.add_parser('merge')
    m.add_argument('--split', required=True)
    m.add_argument('--pools')
    m.add_argument('--calib')
    m.add_argument('--out', required=True)
    m.add_argument('--allow-partial', action='store_true')
    m.add_argument('files', nargs='+')
    sub.add_parser('selftest')
    a = ap.parse_args()
    {'run': cmd_run, 'merge': cmd_merge, 'selftest': lambda _: selftest()}[a.cmd](a)
