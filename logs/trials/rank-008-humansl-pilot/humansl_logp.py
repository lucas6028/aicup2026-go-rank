"""rank-008: score each target-player move with KataGo's humanSL model under several rank profiles.

For every game of the chosen held-out questions (rank-007, one question per player), sample up
to --moves of the target player's moves, and for each humanSL profile ask KataGo for the human
policy at the position before that move (1 visit = one raw network evaluation). Record
log P(played move | position, profile). Summing these per question gives one log-likelihood
per profile; score_pilot.py turns that curve into a level with a cross-validated classifier.

KataGo runs as an analysis engine with the humanSL net as its only model, so the result's
"policy" is the human policy for the query's humanSLProfile. Move history is kept as network
input (ignorePreRootHistory = false in humansl_analysis.cfg). Rules: chinese, komi 7.5
(training SGFs carry no komi or handicap tags).

Writes <out>.npz: qids, labels, gq, colors, profiles, turns (n_games, M; -1 = unused slot),
logp and top1 (n_games, M, K; NaN / -1 where missing), n_moves (per game).

Usage (from Task2_Project/):
    ..\\..\\ai-cup-go\\.venv\\Scripts\\python.exe -I -X utf8 logs\\trials\\rank-008-humansl-pilot\\humansl_logp.py --per-level 1 --out <npz>
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))     # Task2_Project
sys.path.insert(0, os.path.join(PROJ, 'src'))

import numpy as np

from heldout_questions import load_heldout                        # noqa: E402

KATAGO = os.path.join(PROJ, 'ext', 'katago', 'bin', 'katago.exe')
MODEL = os.path.join(PROJ, 'ext', 'katago', 'b18c384nbt-humanv0.bin.gz')
CFG = os.path.join(HERE, 'humansl_analysis.cfg')
PROFILES = ['rank_15k', 'rank_11k', 'rank_8k', 'rank_5k', 'rank_2k', 'rank_1d',
            'rank_2d', 'rank_3d', 'rank_4d', 'rank_5d', 'rank_6d', 'rank_8d']
GTP_COLS = 'ABCDEFGHJKLMNOPQRST'          # GTP skips the letter I
MOVE_RE = re.compile(r';([BW])\[([a-s]{2}|tt|)\]')
MAX_IN_FLIGHT = 256                       # queries sent but not yet fully answered


def parse_moves(sgf):
    return MOVE_RE.findall(sgf)


def is_pass(xy):
    return xy in ('', 'tt')


def gtp(xy):
    if is_pass(xy):
        return 'pass'
    x, y = ord(xy[0]) - 97, ord(xy[1]) - 97     # SGF: x = column from left, y = row from top
    return '%s%d' % (GTP_COLS[x], 19 - y)


def policy_index(xy):
    """KataGo's policy array is row-major from the top-left (A19); index 361 is pass."""
    if is_pass(xy):
        return 361
    x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
    return y * 19 + x


def plan_games(sgfs, colors, n_moves, seed):
    """Per game: the move list and the sampled turn numbers of the target player's (non-pass) moves."""
    rng = np.random.default_rng(seed)
    plans = []
    for sgf, c in zip(sgfs, colors):
        mv = parse_moves(sgf)
        own = [t for t, (col, xy) in enumerate(mv) if col == c and not is_pass(xy)]
        if len(own) > n_moves:
            own = sorted(rng.choice(own, n_moves, replace=False).tolist())
        plans.append((mv, own))
    return plans


def query(qid, mv, turns, profile):
    last = max(turns)
    return json.dumps({
        'id': qid,
        'moves': [[col, gtp(xy)] for col, xy in mv[:last]],
        'initialStones': [],
        'initialPlayer': mv[0][0],
        'rules': 'chinese',
        'komi': 7.5,
        'boardXSize': 19,
        'boardYSize': 19,
        'analyzeTurns': turns,
        'maxVisits': 1,
        'includePolicy': True,
        'overrideSettings': {'humanSLProfile': profile},
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--per-level', type=int, required=True, help='first k held-out questions of each level')
    ap.add_argument('--moves', type=int, default=30, help='target-player moves sampled per game')
    ap.add_argument('--profiles', default=','.join(PROFILES))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--chunk-evals', type=int, default=30000,
                    help='evaluations per KataGo process; a partial npz is saved after each (resume = rerun)')
    args = ap.parse_args()
    profiles = args.profiles.split(',')
    K = len(profiles)

    qids, labels, sgfs, colors, gq = load_heldout(per_level=args.per_level)
    plans = plan_games(sgfs, colors, args.moves, args.seed)
    n = len(plans)
    M = args.moves
    turns = np.full((n, M), -1, np.int32)
    slot = []                                   # per game: {turn number: slot}
    for g, (_, own) in enumerate(plans):
        turns[g, :len(own)] = own
        slot.append({t: i for i, t in enumerate(own)})
    logp = np.full((n, M, K), np.nan, np.float32)
    top1 = np.full((n, M, K), -1, np.int8)
    qdone = np.zeros((n, K), bool)              # (game, profile) query fully answered
    partial = os.path.splitext(args.out)[0] + '.partial.npz'
    if os.path.exists(partial):                 # resume: same seed -> same sampled turns
        p = np.load(partial)
        assert (p['turns'] == turns).all() and [str(x) for x in p['profiles']] == profiles
        logp, top1, qdone = p['logp'].copy(), p['top1'].copy(), p['qdone'].copy()
        print('resumed from %s: %d of %d queries done' % (partial, qdone.sum(), qdone.size), flush=True)
    n_evals = int(sum(len(own) for _, own in plans)) * K
    print('%d questions, %d games, %d profiles, up to %d moves/game -> %d evaluations'
          % (len(qids), n, K, M, n_evals), flush=True)

    # Interleave levels (question 0 of every level, then question 1, ...) so a partial run already
    # holds complete questions for all levels.
    q_order = np.array([int(str(q).rsplit('_', 1)[1]) for q in qids])
    games = sorted(range(n), key=lambda g: (q_order[gq[g]], labels[gq[g]], g))
    todo = [(g, k) for g in games if plans[g][1] for k in range(K) if not qdone[g, k]]
    chunks, cur, cur_ev = [], [], 0
    for g, k in todo:                           # restart KataGo every ~chunk_evals (it slowed down in one long run)
        cur.append((g, k))
        cur_ev += len(plans[g][1])
        if cur_ev >= args.chunk_evals:
            chunks.append(cur)
            cur, cur_ev = [], 0
    if cur:
        chunks.append(cur)
    errors, warnings = [], []
    done = [int(sum(len(plans[g][1]) for g, k in zip(*np.nonzero(qdone))))]
    t_start = time.time()
    done_at_start = done[0]
    for ci, chunk in enumerate(chunks):
        run_chunk(chunk, plans, profiles, slot, logp, top1, qdone, errors, warnings, done, n_evals,
                  t_start, done_at_start, os.path.splitext(args.out)[0] + '_katago.log')
        np.savez(partial, turns=turns, profiles=np.array(profiles), logp=logp, top1=top1, qdone=qdone)
        el = time.time() - t_start
        print('  chunk %d/%d saved: %d/%d evals, %.0f s, %.0f evals/s this run'
              % (ci + 1, len(chunks), done[0], n_evals, el, (done[0] - done_at_start) / max(el, 1e-9)), flush=True)
    el = time.time() - t_start

    got = int(np.isfinite(logp).sum())
    print('done: %d/%d evals, this run %.0f s (%.0f evals/s); %d errors, %d warnings, %d non-finite'
          % (done[0], n_evals, el, (done[0] - done_at_start) / max(el, 1e-9), len(errors), len(warnings),
             done[0] - got), flush=True)
    for r in (errors + warnings)[:5]:
        print('  ', json.dumps(r)[:300], flush=True)
    n_mv = np.array([len(mv) for mv, _ in plans])
    np.savez(args.out, qids=qids.astype(str), labels=labels, gq=gq, colors=colors.astype(str), profiles=np.array(profiles),
             turns=turns, logp=logp, top1=top1, n_moves=n_mv, seconds=el, qdone=qdone)
    print('wrote', args.out, flush=True)


def run_chunk(chunk, plans, profiles, slot, logp, top1, qdone, errors, warnings, done, n_evals,
              t_start, done_at_start, log_path):
    """One KataGo process answers the (game, profile) queries in chunk, then exits."""
    stderr_log = open(log_path, 'a', encoding='utf-8')
    proc = subprocess.Popen([KATAGO, 'analysis', '-config', CFG, '-model', MODEL],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr_log,
                            cwd=HERE, text=True, encoding='utf-8', bufsize=1)
    remaining = {}                              # query id -> responses still expected
    lock = threading.Lock()
    slots_free = threading.Semaphore(MAX_IN_FLIGHT)

    def reader():
        for line in proc.stdout:
            r = json.loads(line)
            if 'error' in r or 'warning' in r:
                (errors if 'error' in r else warnings).append(r)
                if 'error' in r and r.get('id') in remaining:
                    with lock:
                        remaining.pop(r['id'])
                    slots_free.release()
                continue
            g, k = map(int, r['id'].split('|'))
            t = r['turnNumber']
            pol = r.get('humanPolicy') or r['policy']
            mv = plans[g][0][t]
            p = pol[policy_index(mv[1])]
            i = slot[g][t]
            logp[g, i, k] = np.log(p) if p > 0 else np.nan
            top1[g, i, k] = int(np.argmax(pol) == policy_index(mv[1]))
            with lock:
                done[0] += 1
                remaining[r['id']] -= 1
                finished = remaining[r['id']] == 0
                if finished:
                    remaining.pop(r['id'])
                    qdone[g, k] = True
                if done[0] % 20000 == 0:
                    el = time.time() - t_start
                    print('  %d/%d evals  %.0f s  %.0f evals/s' % (done[0], n_evals, el,
                                                                  (done[0] - done_at_start) / el), flush=True)
            if finished:
                slots_free.release()

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    for g, k in chunk:
        mv, own = plans[g]
        qid = '%d|%d' % (g, k)
        slots_free.acquire()
        with lock:
            remaining[qid] = len(own)
        proc.stdin.write(query(qid, mv, own, profiles[k]) + '\n')
    proc.stdin.flush()
    while True:
        with lock:
            if not remaining:
                break
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    proc.stdin.close()
    proc.wait(timeout=60)
    th.join(timeout=10)
    stderr_log.close()


if __name__ == '__main__':
    main()
