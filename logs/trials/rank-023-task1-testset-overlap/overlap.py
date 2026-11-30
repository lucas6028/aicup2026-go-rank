"""rank-023: can the Task 1 (player identification) test package help Task 2 (rank)?

Read-only. No model, no rank label is fitted. Three questions:
  1. What is in the Task 1 package (players, games per player, colours, HD, length)?
  2. Is any Task 1 game the same record as a Task 2 test game or a training game?
     (exact move sequence, and a 40-move prefix under the 8 board symmetries)
  3. Are Task 2 question players among the Task 1 candidates? Task 1's Naive Bayes
     (rank-004's vectorised port, same token families and weights) scores each
     question against a candidate gallery. Calibrated with
       positive control: Task 1's own questions (the answer is in the gallery by rule),
       negative control: questions built from training players (not in the gallery).

usage: python -I -X utf8 overlap.py <Task2_Project> <team repo root> <out.json>
"""
import csv, hashlib, json, os, sys, time
import numpy as np
import scipy.sparse as sp

T2, TEAM, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(T2, 'src'))
from go_data import MOVE_RE, HD_RE, sgf_to_pt  # noqa: E402
import pandas as pd  # noqa: E402

T1DIR = os.path.join(TEAM, 'Go_Dataset', 'task1_tests')
DATA = os.path.join(T2, 'data')
csv.field_size_limit(10**9)
t0 = time.time()
rep = {}


def log(*a):
    print(*a, flush=True)


def parse(s):
    pairs = MOVE_RE.findall(s)
    pts = np.array([sgf_to_pt(p) for _, p in pairs], np.int16)
    ok = all(c == ('B' if i % 2 == 0 else 'W') for i, (c, _) in enumerate(pairs))
    h = HD_RE.search(s)
    h64 = int.from_bytes(hashlib.blake2b(pts.tobytes(), digest_size=8).digest(), 'little', signed=True)
    return pts, (int(h.group(1)) if h else -1), h64, ok


# ---------------- 1. load the Task 1 package ----------------
# one record per game: (set, owner key, colour, pts, hd, h64)
G = []          # games
bad = 0
for tag, fn in (('cand_pub', 'candidates_public'), ('cand_priv', 'candidates_private'),
                ('cand2_pub', 'candidates2_public'), ('cand2_priv', 'candidates2_private')):
    for r in csv.DictReader(open(os.path.join(T1DIR, 'player_identification_%s.csv' % fn), newline='', encoding='utf-8')):
        pts, hd, h64, ok = parse(r['sgf_content']); bad += not ok
        G.append((tag, r['player_id'], r['color'], pts, hd, h64))
for tag, fn in (('q_pub', 'test_public'), ('q_priv', 'test_private'),
                ('q2_pub', 'test2_public'), ('q2_priv', 'test2_private')):
    for r in csv.DictReader(open(os.path.join(T1DIR, 'player_identification_%s.csv' % fn), newline='', encoding='utf-8')):
        for i in range(1, int(r['num_games']) + 1):
            pts, hd, h64, ok = parse(r['sgf_%d' % i]); bad += not ok
            G.append((tag, r['question_id'], r['color_%d' % i], pts, hd, h64))
log('Task 1 games loaded: %d   not black-first/alternating: %d   [%.0fs]' % (len(G), bad, time.time() - t0))
gset = np.array([g[0] for g in G]); gown = np.array([g[1] for g in G]); gcol = np.array([g[2] for g in G])
glen = np.array([len(g[3]) for g in G]); ghd = np.array([g[4] for g in G]); gh = np.array([g[5] for g in G], np.int64)

rep['sets'] = {}
log('\n=== 1. contents ===')
log('%-10s %7s %7s %-22s %6s %6s %6s %6s %7s' % ('set', 'owners', 'games', 'games/owner (min-med-max)', 'black', 'HD0', 'HD1', 'HD>=2', 'len'))
for tag in ('cand_pub', 'cand_priv', 'q_pub', 'q_priv', 'cand2_pub', 'cand2_priv', 'q2_pub', 'q2_priv'):
    m = gset == tag
    _, cnt = np.unique(gown[m], return_counts=True)
    d = dict(owners=int(len(cnt)), games=int(m.sum()), per_owner=[int(cnt.min()), float(np.median(cnt)), int(cnt.max())],
             black=float((gcol[m] == 'B').mean()), hd0=float((ghd[m] == 0).mean()), hd1=float((ghd[m] == 1).mean()),
             hd2p=float((ghd[m] >= 2).mean()), hd_missing=int((ghd[m] < 0).sum()), mean_len=float(glen[m].mean()))
    rep['sets'][tag] = d
    log('%-10s %7d %7d %-22s %6.3f %6.3f %6.3f %6.3f %7.1f' % (tag, d['owners'], d['games'], '%d - %g - %d' % tuple(d['per_owner']),
                                                             d['black'], d['hd0'], d['hd1'], d['hd2p'], d['mean_len']))
# mixed colours inside one test2 question / one candidate2 player
for tag in ('q2_pub', 'q2_priv', 'cand2_pub', 'cand2_priv'):
    m = gset == tag
    df = pd.DataFrame({'o': gown[m], 'b': gcol[m] == 'B'}).groupby('o').b.agg(['sum', 'count'])
    log('%s: owners with both colours %d / %d; black games per owner min %d median %g max %d'
        % (tag, int(((df['sum'] > 0) & (df['sum'] < df['count'])).sum()), len(df), df['sum'].min(), df['sum'].median(), df['sum'].max()))

# ---------------- 2. exact game overlap ----------------
log('\n=== 2. same game record? ===')
tg = pd.read_csv(os.path.join(DATA, 'test_games.csv'), keep_default_na=False)
tr = pd.read_csv(os.path.join(DATA, 'train_games.csv'), usecols=['gid', 'level', 'player_id', 'color', 'n_moves', 'h64', 'start'],
                 dtype={'player_id': str})
hd_tr = pd.read_csv(os.path.join(DATA, 'train_hd.csv'))
assert (hd_tr.gid.to_numpy() == tr.gid.to_numpy()).all()
tr['hd'] = hd_tr.hd.to_numpy()
tmv = np.load(os.path.join(DATA, 'test_moves.npy'), mmap_mode='r')
trmv = np.load(os.path.join(DATA, 'train_moves.npy'), mmap_mode='r')
# the hash here must be the hash stored in the packed tables: check on test game 0
g0 = np.asarray(tmv[tg.start[0]:tg.start[0] + tg.n_moves[0]], np.int16)
assert int.from_bytes(hashlib.blake2b(g0.tobytes(), digest_size=8).digest(), 'little', signed=True) == int(tg.h64[0])
u, c = np.unique(gh, return_counts=True)
log('Task 1 games %d, distinct move sequences %d (repeats inside the package: %d)' % (len(gh), len(u), int((c > 1).sum())))
dupk = u[c > 1]
if len(dupk):
    for k in dupk[:10]:
        ii = np.flatnonzero(gh == k)
        log('   repeat: ' + ' | '.join('%s %s %s len %d' % (gset[i], gown[i], gcol[i], glen[i]) for i in ii))
in_test = np.isin(gh, tg.h64.to_numpy())
in_train = np.isin(gh, tr.h64.to_numpy())
log('Task 1 games identical to a Task 2 test game: %d' % in_test.sum())
log('Task 1 games identical to a training game:    %d' % in_train.sum())
rep['exact'] = dict(t1_games=int(len(gh)), t1_distinct=int(len(u)), same_as_task2_test=int(in_test.sum()), same_as_train=int(in_train.sum()))
for i in np.flatnonzero(in_test)[:20]:
    j = np.flatnonzero(tg.h64.to_numpy() == gh[i])[0]
    log('   %s %s %s len %d  ==  %s %s len %d' % (gset[i], gown[i], gcol[i], glen[i], tg.question_id[j], tg.color[j], tg.n_moves[j]))
for i in np.flatnonzero(in_train)[:20]:
    j = np.flatnonzero(tr.h64.to_numpy() == gh[i])[0]
    log('   %s %s %s len %d  ==  train %s %s %s len %d' % (gset[i], gown[i], gcol[i], glen[i], tr.level[j], tr.player_id[j], tr.color[j], tr.n_moves[j]))

# 40-move prefix, 8 symmetries
K = 40
SYM = np.zeros((8, 362), np.int64)
ys, xs = np.divmod(np.arange(361), 19)
k = 0
for sw in (0, 1):
    for fx in (0, 1):
        for fy in (0, 1):
            x, y = (ys, xs) if sw else (xs, ys)
            x = 18 - x if fx else x
            y = 18 - y if fy else y
            SYM[k, :361] = y * 19 + x; SYM[k, 361] = 361; k += 1
R = np.random.default_rng(0).integers(1, 2**63, size=K, dtype=np.uint64) | np.uint64(1)


def pre_hash(P):
    return (P.astype(np.uint64) * R).sum(axis=1)


def prefixes(starts, lens, mv):
    keep = np.flatnonzero(lens >= K)
    P = np.empty((len(keep), K), np.int64)
    for a in range(0, len(keep), 100_000):
        s = starts[keep[a:a + 100_000]]
        P[a:a + 100_000] = np.asarray(mv[s[:, None] + np.arange(K)])
    return keep, P


k1 = np.flatnonzero(glen >= K)
P1 = np.stack([G[i][3][:K] for i in k1]).astype(np.int64)
kt, Pt = prefixes(tg.start.to_numpy(), tg.n_moves.to_numpy(), tmv)
ktr, Ptr = prefixes(tr.start.to_numpy(), tr.n_moves.to_numpy(), trmv)
ht, htr = pre_hash(Pt), pre_hash(Ptr)
hits_t, hits_tr = [], []
for s in range(8):
    hs = pre_hash(SYM[s][P1])
    hits_t.append(int(np.isin(hs, ht).sum())); hits_tr.append(int(np.isin(hs, htr).sum()))
# positive control: a rotated copy of 100 test prefixes must be found
ctrl = int(np.isin(pre_hash(SYM[5][SYM[3][Pt[:100]]]), np.concatenate([pre_hash(SYM[s][Pt[:100]]) for s in range(8)])).sum())
log('40-move prefix, per symmetry: Task 1 vs Task 2 test %s ; Task 1 vs training %s' % (hits_t, hits_tr))
log('   (games with >= 40 moves: Task 1 %d, test %d, training %d; rotated-copy control found %d / 100)' % (len(k1), len(kt), len(ktr), ctrl))
rep['prefix40'] = dict(vs_task2_test=hits_t, vs_train=hits_tr, control=ctrl)
del Ptr, htr

# ---------------- 3. same players? Task 1 Naive Bayes ----------------
FAM = {'op': 20 * 362, 'bg': 362 * 362, 'rs': 3 * 82, 'ln': 18, 'sf': 27}
W_T1 = {'op': 4, 'bg': 4, 'rs': 2, 'ln': 1, 'sf': 2}
ALPHA = 0.1


def tokenize(moves, starts, lens, par):
    """rank-004's vectorised port of Task1 features.game_tokens (sym=False)."""
    gi = np.repeat(np.arange(len(lens)), lens)
    i = np.arange(len(moves)) - np.repeat(starts, lens)
    parr = np.repeat(par, lens); nrep = np.repeat(lens, lens)
    own = (i % 2) == parr
    p = moves.astype(np.int64); y, x = p // 19, p % 19
    j = (i - parr) // 2
    ph = np.where(j < 25, 0, np.where(j < 75, 1, 2)); onb = p < 361
    out = {}
    m = own & (j < 20)
    out['op'] = (gi[m], (j * 362 + p)[m])
    nxt = np.zeros_like(p); nxt[:-2] = p[2:]
    m2 = m & (i + 2 < nrep)
    out['bg'] = (gi[m2], (p * 362 + nxt)[m2])
    prev = np.zeros_like(p); prev[1:] = p[:-1]
    m3 = own & (i >= 1) & onb & (prev < 361)
    dx, dy = x - prev % 19, y - prev // 19
    far = np.maximum(np.abs(dx), np.abs(dy)) > 4
    rs = np.where(far, ph * 82 + 81, ph * 82 + (dx + 4) * 9 + (dy + 4))
    out['rs'] = (gi[m3], rs[m3])
    line = np.minimum(np.minimum(x, y), np.minimum(18 - x, 18 - y)) + 1
    m4 = own & onb
    out['ln'] = (gi[m4], (ph * 6 + np.minimum(line, 6) - 1)[m4])
    prev2 = np.zeros_like(p); prev2[2:] = p[:-2]
    m5 = own & (j >= 1) & onb & (prev2 < 361)
    d = np.maximum(np.abs(x - prev2 % 19), np.abs(y - prev2 // 19))
    out['sf'] = (gi[m5], (ph * 9 + np.minimum(d, 8))[m5])
    return out


CANON = False


def canon(g):
    """Turn/flip the board so the first 6 moves are lexicographically smallest: removes board orientation."""
    return min((SYM[s][g] for s in range(8)), key=lambda a: tuple(a[:6]))


def rows(game_list, cols, rowidx, nrows):
    """game_list: list of int16 arrays; cols: 0 black / 1 white per game; -> {fam: csr [nrows x V]}"""
    if CANON:
        game_list = [canon(g) for g in game_list]
    lens = np.array([len(g) for g in game_list], np.int64)
    mv = np.concatenate(game_list) if len(game_list) else np.zeros(0, np.int16)
    st = np.concatenate([[0], np.cumsum(lens)[:-1]]) if len(lens) else np.zeros(0, np.int64)
    tok = tokenize(mv, st, lens, np.asarray(cols, np.int64))
    rowidx = np.asarray(rowidx)
    return {f: sp.csr_matrix((np.ones(len(g), np.float32), (rowidx[g], t)), shape=(nrows, FAM[f])) for f, (g, t) in tok.items()}


def nb_scores(Qf, Gf):
    seen = np.asarray(Gf.sum(0)).ravel() > 0
    Qf = Qf @ sp.diags(seen.astype(np.float32))
    V = seen.sum()
    L = Gf.tocsr(copy=True).astype(np.float64); L.data = np.log1p(L.data / ALPHA)
    tot = np.asarray(Gf.sum(1)).ravel(); ntok = np.asarray(Qf.sum(1)).ravel()
    S = (Qf @ L.T).toarray() + ntok[:, None] * (np.log(ALPHA) - np.log(tot + ALPHA * V))[None, :]
    return S / np.maximum(ntok, 1)[:, None]


def match(Q, Gal):
    tot = 0
    for f, w in W_T1.items():
        s = nb_scores(Q[f], Gal[f])
        tot = tot + w * (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
    return tot


def gap(S):
    o = np.sort(S, 1)
    return o[:, -1] - o[:, -2]


def pct(a):
    return '  '.join('%d%%=%6.2f' % (q, np.percentile(a, q)) for q in (10, 50, 90, 99))


def questions_from(tag, colour=None):
    """Task 1 question set -> (ids, list of game lists, list of colour lists)"""
    m = np.flatnonzero(gset == tag)
    ids, gl, cl = [], [], []
    for q in pd.unique(gown[m]):
        ii = m[gown[m] == q]
        if colour is not None:
            ii = ii[gcol[ii] == colour]
        if len(ii):
            ids.append(q); gl.append([G[i][3] for i in ii]); cl.append([int(gcol[i] == 'W') for i in ii])
    return ids, gl, cl


def qrows(gl, cl):
    flat = [g for q in gl for g in q]; fc = [c for q in cl for c in q]
    ridx = np.repeat(np.arange(len(gl)), [len(q) for q in gl])
    return rows(flat, fc, ridx, len(gl))


# Task 2 questions, by colour
t2q = {}
for c in ('B', 'W'):
    sub = tg[tg.color == c]
    ids, gl, cl = [], [], []
    for q, d in sub.groupby('question_id', sort=False):
        ids.append(q)
        gl.append([np.asarray(tmv[s:s + n], np.int16) for s, n in zip(d.start, d.n_moves)])
        cl.append([int(c == 'W')] * len(d))
    t2q[c] = (ids, gl, cl)
log('\nTask 2 questions: black %d, white %d' % (len(t2q['B'][0]), len(t2q['W'][0])))

# negative control: questions from training players (HD<=1 games, one colour, sizes like the test)
rng = np.random.default_rng(23)
def train_questions(colour, sizes, n_each):
    sub = tr[(tr.color == colour) & (tr.hd <= 1)]
    cnt = sub.groupby('player_id').size()
    gl, cl = [], []
    for n in sizes:
        pl = rng.choice(cnt[cnt >= n].index.to_numpy(), n_each, replace=False)
        for p in pl:
            d = sub[sub.player_id == p].sample(n, random_state=int(rng.integers(1 << 30)))
            gl.append([np.asarray(trmv[s:s + m], np.int16) for s, m in zip(d.start, d.n_moves)])
            cl.append([int(colour == 'W')] * n)
    return gl, cl


def frac(t, neg, pos, q):
    """share of t that looks like pos rather than neg, from the exceedance of neg's q-th percentile"""
    th = np.percentile(neg, q)
    pt, pn, pp = (t > th).mean(), (neg > th).mean(), (pos > th).mean()
    se = np.sqrt(pt * (1 - pt) / len(t) + pn * (1 - pn) / len(neg)) / (pp - pn)
    return (pt - pn) / (pp - pn), se, pp


def run(key, title):
    global CANON
    CANON = key == '_canon'
    rng_state = rng.bit_generator.state
    log('\n################ %s ################' % title)
    # ---- 3a. original pools: 800 candidates x 100 black games ----
    log('\n=== 3a. Task 2 BLACK questions vs the original Task 1 pools (800 candidates, 100 black games each) ===')
    mg = np.flatnonzero(np.isin(gset, ['cand_pub', 'cand_priv']))
    cand = pd.unique(gown[mg]); cidx = {p: i for i, p in enumerate(cand)}
    is_pub = np.array([p.startswith('pub_') for p in cand])
    Gal = rows([G[i][3] for i in mg], [int(gcol[i] == 'W') for i in mg], [cidx[gown[i]] for i in mg], len(cand))
    res = {}
    for name, (ids, gl, cl) in (('task1 public questions', questions_from('q_pub')), ('task1 private questions', questions_from('q_priv'))):
        S = match(qrows(gl, cl), Gal)
        own = is_pub if 'public' in name else ~is_pub
        top_in_own = own[S.argmax(1)].mean()
        g_own = gap(S[:, own]); g_other = gap(S[:, ~own])
        best_other_over_own = (S[:, ~own].max(1) > S[:, own].max(1)).mean()
        log('%s (%d): top-1 falls in its own pool %.3f' % (name, len(ids), top_in_own))
        log('   gap inside own pool (answer present)   %s' % pct(g_own))
        log('   gap inside the OTHER pool               %s' % pct(g_other))
        res[name] = dict(n=len(ids), top1_in_own_pool=float(top_in_own), gap_own=np.percentile(g_own, [10, 50, 90, 99]).tolist(),
                         gap_other=np.percentile(g_other, [10, 50, 90, 99]).tolist())
        if 'public' in name:
            pos = gap(S)
        else:
            pos = np.concatenate([pos, gap(S)])
    gl, cl = train_questions('B', (5, 10, 15, 20), 150)
    neg = gap(match(qrows(gl, cl), Gal))
    ids, gl, cl = t2q['B']
    St = match(qrows(gl, cl), Gal)
    gt = gap(St)
    thr = np.percentile(neg, 99)
    log('gap top-1 minus top-2 over all 800 candidates:')
    log('   positive control, Task 1 questions (answer present)   n=%4d  %s' % (len(pos), pct(pos)))
    log('   negative control, training players (answer absent)    n=%4d  %s' % (len(neg), pct(neg)))
    log('   Task 2 black questions                                n=%4d  %s' % (len(gt), pct(gt)))
    log('   above the 99th pct of the negative control (%.2f): Task 2 %d / %d (%.1f%%) ; positive control %.1f%% ; expected by chance 1%%'
        % (thr, (gt > thr).sum(), len(gt), 100 * (gt > thr).mean(), 100 * (pos > thr).mean()))
    for q in (50, 75, 90):
        f, se, pp = frac(gt, neg, pos, q)
        log('   share of Task 2 black questions whose player is in the pools, read at the negative control\'s %d-th pct: '
            '%+.3f +- %.3f (positive control above it: %.2f)' % (q, f, se, pp))
    res['share_in_pool'] = {str(q): list(map(float, frac(gt, neg, pos, q)[:2])) for q in (50, 75, 90)}
    nsz = np.array([len(q) for q in gl])
    for n in (5, 10, 15, 20):
        log('      Task 2 questions with %2d games: %d / %d above' % (n, (gt[nsz == n] > thr).sum(), (nsz == n).sum()))
    res['pos'] = np.percentile(pos, [10, 50, 90, 99]).tolist(); res['neg'] = np.percentile(neg, [10, 50, 90, 99]).tolist()
    res['task2_black'] = dict(n=int(len(gt)), pct=np.percentile(gt, [10, 50, 90, 99]).tolist(), thr=float(thr), above=int((gt > thr).sum()),
                              pos_above=float((pos > thr).mean()),
                              top=[(ids[i], cand[St[i].argmax()], float(gt[i]), int(nsz[i])) for i in np.argsort(-gt)[:10]])
    log('   ten largest Task 2 gaps: ' + ', '.join('%s->%s %.1f (%d games)' % t for t in res['task2_black']['top']))
    rep['orig_pools' + key] = res

    # ---- 3b. new pools: 10 games per candidate, both colours ----
    log('\n=== 3b. Task 2 questions vs the NEW Task 1 pools (10 games per candidate, both colours), per colour ===')
    res2 = {}
    m2 = np.flatnonzero(np.isin(gset, ['cand2_pub', 'cand2_priv']))
    for c in ('B', 'W'):
        mc = m2[gcol[m2] == c]
        cand2 = pd.unique(gown[mc]); c2 = {p: i for i, p in enumerate(cand2)}
        Gal2 = rows([G[i][3] for i in mc], [int(c == 'W')] * len(mc), [c2[gown[i]] for i in mc], len(cand2))
        per = np.bincount([c2[gown[i]] for i in mc])
        # positive control: the same-colour games of the Task 1 new questions (answer is in the pool, pub+priv pooled)
        pi, pg, pc = questions_from('q2_pub', c); qi, qg, qc = questions_from('q2_priv', c)
        pos = gap(match(qrows(pg + qg, pc + qc), Gal2)); psz = np.array([len(q) for q in pg + qg])
        gl, cl = train_questions(c, (5, 10, 15, 20), 150)
        neg = gap(match(qrows(gl, cl), Gal2))
        neg2 = None
        if c == 'B':                 # test-population control: the original Task 1 questions (black, 5-20 games)
            oi, og, oc = questions_from('q_pub'); pi2, pg2, pc2 = questions_from('q_priv')
            neg2 = gap(match(qrows(og + pg2, oc + pc2), Gal2))
        ids, gl, cl = t2q[c]
        S2 = match(qrows(gl, cl), Gal2)
        gt = gap(S2)
        thr = np.percentile(neg, 99)
        log('colour %s: %d candidates with %s-games (median %g per candidate)' % (c, len(cand2), c, np.median(per)))
        log('   positive control, new Task 1 questions (1-5 games)  n=%4d  %s   above thr %.1f%% (with >=3 games: %.1f%%)'
            % (len(pos), pct(pos), 100 * (pos > thr).mean(), 100 * (pos[psz >= 3] > thr).mean()))
        log('   negative control, training players (5-20 games)     n=%4d  %s' % (len(neg), pct(neg)))
        log('   Task 2 questions (5-20 games)                       n=%4d  %s   above thr (%.2f): %d (%.1f%%)'
            % (len(gt), pct(gt), thr, (gt > thr).sum(), 100 * (gt > thr).mean()))
        if neg2 is not None:
            log('   original Task 1 questions, black (5-20 games)       n=%4d  %s   above thr: %d (%.1f%%)'
                % (len(neg2), pct(neg2), (neg2 > thr).sum(), 100 * (neg2 > thr).mean()))
        hit = np.flatnonzero(gt > thr)
        tops = cand2[S2[hit].argmax(1)]
        hdq = tg.groupby('question_id').hd.mean()
        log('   Task 2 hits: %d questions -> %d distinct candidates; HD1 share of the hit questions %.2f (all %s questions %.2f)'
            % (len(hit), len(set(tops)), np.mean([hdq[ids[i]] for i in hit]) if len(hit) else float('nan'), c,
               np.mean([hdq[q] for q in ids])))
        log('      ' + ', '.join('%s->%s %.1f' % (ids[i], t, gt[i]) for i, t in zip(hit, tops)))
        res2[c] = dict(hits=[(ids[i], str(t), float(gt[i])) for i, t in zip(hit, tops)], candidates=int(len(cand2)), pos=np.percentile(pos, [10, 50, 90, 99]).tolist(), neg=np.percentile(neg, [10, 50, 90, 99]).tolist(),
                       task2=np.percentile(gt, [10, 50, 90, 99]).tolist(), thr=float(thr), above=int((gt > thr).sum()), n=int(len(gt)),
                       pos_above=float((pos > thr).mean()))
    rep['new_pools' + key] = res2

    rng.bit_generator.state = rng_state      # the same training questions in both runs


run('', 'games as recorded')
run('_canon', 'every game turned to one canonical orientation (first 6 moves)')
json.dump(rep, open(OUT, 'w'), indent=1)
log('\ndone %.0fs' % (time.time() - t0))
