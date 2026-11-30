"""rank-014: per-game KataGo humanSL features (generalised from rank-008 humansl_logp.py).

For every requested game, sample up to --moves moves of the target player's colour (non-pass;
seeded by (seed, source, gid, role) so reruns and every split use the same recipe), and for each
humanSL profile ask KataGo (humanSL net only, 1 visit = one raw evaluation) for the human policy
at the position before the move. Record log P(played move) and top-move match.

Inputs (one of):
  --split test                     all games of data/test_games.csv (colour = its `color` column)
  --split dev|holdout              gids from --pools (data/pools_v2.csv): (core gid lists, ';'-joined, of the rows with `split`
                                   equal to the split); colour = train_games.csv `color`
  --gids-csv F                     csv with a gid column (train games)
--role own (default) scores the target colour's moves; --role opp scores the other colour's moves.

Outputs, next to --out (default data/humansl/humansl_<split>.npz):
  <out>.partial.npz  resumable raw state (turns, logp, top1, qdone)
  <out>              gid, feat [N,F], feat_names, profiles, plus raw logp_move [N,M,K], top1 [N,M,K], turns [N,M]
feat = [mean logP per profile (K), top-match rate per profile (K), n_scored, n_own_total]
No per-game class logp [N,10] is written (no principled 10-way mapping from KGS-scale profiles).

Safety: KataGo restarts every --chunk-evals; a reader-thread exception or a stall of --stall-s
seconds fails the run instead of hanging; --max-minutes stops cleanly after a chunk (rerun resumes).

Usage (from Task2_Project/):
  ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -X utf8 src\\humansl_feats.py --split test --max-minutes 25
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

DATA = os.environ.get('HUMANSL_DATA', _DATA)       # Kaggle: folder with the packed moves + csv

KDIR = os.path.join(PROJ, 'ext', 'katago')
KATAGO = os.environ.get('HUMANSL_KATAGO', os.path.join(KDIR, 'bin', 'katago.exe'))
MODEL = os.environ.get('HUMANSL_MODEL', os.path.join(KDIR, 'b18c384nbt-humanv0.bin.gz'))
CFG = os.environ.get('HUMANSL_CFG', os.path.join(KDIR, 'humansl_analysis_v2.cfg'))
# rank-008 "every other profile" set (score_pilot.py: prof[::2] of the 12)
PROFILES = ['rank_15k', 'rank_8k', 'rank_2k', 'rank_2d', 'rank_4d', 'rank_6d']
GTP_COLS = 'ABCDEFGHJKLMNOPQRST'
MAX_IN_FLIGHT = 256
# komi by HD tag: HD[0] standard 7.5; HD[1] = no-komi game (Fox rang-xian) -> 0.0 (chosen 2026-11-09)
KOMI = {0: 7.5, 1: 0.0}   # HD>=2 (train only; no handicap stones in the SGF, test has none): komi 0.0, flagged by the saved `hd` array
SRC_ID = {'train': 1, 'test': 2}


def load_jobs(args):
    """-> source ('train'/'test'), DataFrame of games (gid, start, n_moves, color)."""
    if args.split == 'test' and not args.gids_csv:
        return 'test', pd.read_csv(os.path.join(DATA, 'test_games.csv'))
    g = pd.read_csv(os.path.join(DATA, 'train_games.csv'))
    if args.gids_csv:
        sel = pd.read_csv(args.gids_csv)
    else:
        pools = pd.read_csv(args.pools)
        pools = pools[pools['split'] == args.split]
        sel = pd.DataFrame({'gid': [int(x) for c in pools['core'].dropna().astype(str) for x in c.split(';') if x]})
    gids = np.unique(sel['gid'].to_numpy(np.int64))
    g = g.set_index('gid').loc[gids].reset_index()
    hd_path = os.path.join(DATA, 'train_hd.csv')
    if not os.path.exists(hd_path):
        raise SystemExit('data/train_hd.csv (gid,hd) missing: komi depends on HD, wait for datav11')
    g['hd'] = g['gid'].map(pd.read_csv(hd_path).set_index('gid')['hd'])
    assert g['hd'].notna().all() and (g['hd'] >= 0).all(), 'bad HD values'
    return 'train', g


def plan(source, g, moves, role, n_moves, seed):
    """Per game the turn numbers (indices into the move list) to score, sorted."""
    out, n_all = [], []
    for gid, start, n, col in zip(g['gid'], g['start'], g['n_moves'], g['color']):
        mv = moves[int(start):int(start) + int(n)]
        mine = 0 if col == 'B' else 1            # parity of the target's moves (black = even index)
        par = mine if role == 'own' else 1 - mine
        idx = np.arange(par, n, 2)
        idx = idx[mv[idx] != 361]
        n_all.append(len(idx))
        rng = np.random.default_rng([seed, SRC_ID[source], int(gid), 0 if role == 'own' else 1])
        if len(idx) > n_moves:
            idx = np.sort(rng.choice(idx, n_moves, replace=False))
        out.append(idx.astype(np.int32))
    return out, np.array(n_all, np.int32)


def gtp(pt):
    return 'pass' if pt == 361 else '%s%d' % (GTP_COLS[pt % 19], 19 - pt // 19)


def make_query(qid, mv, turns, profile, komi):
    last = int(max(turns))
    return json.dumps({
        'id': qid, 'moves': [['B' if i % 2 == 0 else 'W', gtp(int(p))] for i, p in enumerate(mv[:last])],
        'initialStones': [], 'initialPlayer': 'B', 'rules': 'chinese', 'komi': komi,
        'boardXSize': 19, 'boardYSize': 19, 'analyzeTurns': [int(t) for t in turns], 'maxVisits': 1,
        'includePolicy': True, 'overrideSettings': {'humanSLProfile': profile}})


class Fail(RuntimeError):
    pass


def run_chunk(chunk, komis, mvs, turns_l, slot, profiles, logp, top1, qdone, state, log_path, stall_s):
    stderr_log = open(log_path, 'a', encoding='utf-8')
    proc = subprocess.Popen([KATAGO, 'analysis', '-config', CFG, '-model', MODEL],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_log,
                            cwd=os.path.dirname(CFG), text=True, encoding='utf-8', bufsize=1)
    remaining, lock = {}, threading.Lock()
    slots_free = threading.Semaphore(MAX_IN_FLIGHT)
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
                g, k = map(int, r['id'].split('|'))
                t = r['turnNumber']
                pol = r.get('humanPolicy') or r['policy']
                pt = int(mvs[g][t])
                p = pol[pt]
                i = slot[g][t]
                logp[g, i, k] = np.log(p) if p > 0 else np.nan
                top1[g, i, k] = int(np.argmax(pol) == pt)
                with lock:
                    state['done'] += 1
                    state['last'] = time.time()
                    remaining[r['id']] -= 1
                    fin = remaining[r['id']] == 0
                    if fin:
                        remaining.pop(r['id'])
                        qdone[g, k] = True
                if fin:
                    slots_free.release()
        except BaseException as e:      # noqa: BLE001 - reported to the main thread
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
        for g, k in chunk:
            while not slots_free.acquire(timeout=1.0):
                check()
                if proc.poll() is not None:
                    raise Fail('KataGo exited early (code %s)' % proc.returncode)
            with lock:
                remaining['%d|%d' % (g, k)] = len(turns_l[g])
            proc.stdin.write(make_query('%d|%d' % (g, k), mvs[g], turns_l[g], profiles[k], komis[g]) + '\n')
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


def build_feat(logp, top1, n_all):
    cnt = np.isfinite(logp[:, :, 0]).sum(1)
    t1 = np.where(np.isfinite(logp), top1, np.nan).astype(np.float32)
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore')
        mlp = np.nanmean(logp, axis=1)
        mt = np.nanmean(t1, axis=1)
    return np.concatenate([mlp, mt, cnt[:, None], n_all[:, None]], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', required=True, help='test | dev | holdout (names the output)')
    ap.add_argument('--pools', default=os.path.join(DATA, 'pools_v2.csv'))
    ap.add_argument('--gids-csv')
    ap.add_argument('--role', default='own', choices=['own', 'opp'])
    ap.add_argument('--moves', type=int, default=20)
    ap.add_argument('--profiles', default=','.join(PROFILES))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    ap.add_argument('--shard', default='', help='i/n: every n-th game starting at i (output name gets _s<i>of<n>)')
    ap.add_argument('--limit', type=int, default=0, help='first N games only (smoke test)')
    ap.add_argument('--chunk-evals', type=int, default=30000)
    ap.add_argument('--max-minutes', type=float, default=0, help='stop cleanly after the chunk that passes this')
    ap.add_argument('--stall-s', type=int, default=300)
    args = ap.parse_args()
    profiles = args.profiles.split(',')
    K, M = len(profiles), args.moves
    out = args.out or os.path.join(DATA, 'humansl', 'humansl_%s%s.npz'
                                   % (args.split, '' if args.role == 'own' else '_opp'))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    base = os.path.splitext(out)[0]

    source, g = load_jobs(args)
    if args.limit:
        g = g.iloc[:args.limit]
    if args.shard:
        si, sn = map(int, args.shard.split('/'))
        g = g.iloc[si::sn]
        out = out.replace('.npz', '_s%dof%d.npz' % (si, sn))
        base = os.path.splitext(out)[0]
    g = g.reset_index(drop=True)
    store = GameStore(source, DATA)
    assert (g['hd'] >= 0).all()
    komis = [KOMI.get(int(h), 0.0) for h in g['hd']]
    turns_l, n_all = plan(source, g, store.moves, args.role, M, args.seed)
    n = len(g)
    mvs = [np.asarray(store.moves[int(s):int(s) + int(m)]) for s, m in zip(g['start'], g['n_moves'])]
    turns = np.full((n, M), -1, np.int32)
    slot = []
    for i, t in enumerate(turns_l):
        turns[i, :len(t)] = t
        slot.append({int(x): j for j, x in enumerate(t)})
    logp = np.full((n, M, K), np.nan, np.float32)
    top1 = np.full((n, M, K), -1, np.int8)
    qdone = np.zeros((n, K), bool)
    partial = base + '.partial.npz'
    if os.path.exists(partial):
        p = np.load(partial)
        assert (p['turns'] == turns).all() and [str(x) for x in p['profiles']] == profiles \
            and (p['gid'] == g['gid'].to_numpy()).all(), 'partial file does not match this job'
        logp, top1, qdone = p['logp'].copy(), p['top1'].copy(), p['qdone'].copy()
        print('resumed: %d of %d queries done' % (qdone.sum(), qdone.size), flush=True)
    n_evals = int(sum(len(t) for t in turns_l)) * K
    print('%s/%s: %d games, %d profiles, <=%d moves -> %d evals' % (source, args.split, n, K, M, n_evals),
          flush=True)

    # random but fixed order so any partial file is a uniform subsample
    order = np.random.default_rng(12345).permutation(n)
    todo = [(int(i), k) for i in order if len(turns_l[i]) for k in range(K) if not qdone[i, k]]
    chunks, cur, ev = [], [], 0
    for i, k in todo:
        cur.append((i, k))
        ev += len(turns_l[i])
        if ev >= args.chunk_evals:
            chunks.append(cur)
            cur, ev = [], 0
    if cur:
        chunks.append(cur)
    state = {'done': 0, 'last': time.time(), 'warnings': 0}
    t0 = time.time()
    for ci, chunk in enumerate(chunks):
        t1_, d0 = time.time(), state['done']
        run_chunk(chunk, komis, mvs, turns_l, slot, profiles, logp, top1, qdone, state, base + '_katago.log', args.stall_s)
        np.savez(partial, gid=g['gid'].to_numpy(np.int64), turns=turns, profiles=np.array(profiles),
                 logp=logp, top1=top1, qdone=qdone)
        print('chunk %d/%d: %d evals in %.0f s = %.0f evals/s; total %.0f s, %d/%d queries'
              % (ci + 1, len(chunks), state['done'] - d0, time.time() - t1_,
                 (state['done'] - d0) / max(time.time() - t1_, 1e-9), time.time() - t0,
                 qdone.sum(), qdone.size), flush=True)
        if args.max_minutes and (time.time() - t0) / 60 >= args.max_minutes and ci + 1 < len(chunks):
            print('time budget reached; rerun to resume', flush=True)
            return
    has = np.array([len(t) > 0 for t in turns_l])
    assert qdone[has].all()
    feat = build_feat(logp, top1, n_all)
    names = ['mlp_' + p for p in profiles] + ['top1_' + p for p in profiles] + ['n_scored', 'n_own_total']
    np.savez(out, gid=g['gid'].to_numpy(np.int64), feat=feat, feat_names=np.array(names),
             profiles=np.array(profiles), hd=g['hd'].to_numpy(np.int16), logp_move=logp, top1=top1, turns=turns)
    print('wrote', out, 'finite share %.4f, warnings %d, games without moves %d'
          % (np.isfinite(feat).mean(), state['warnings'], int((~has).sum())), flush=True)


if __name__ == '__main__':
    main()
