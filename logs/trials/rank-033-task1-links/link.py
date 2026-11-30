"""rank-033: are the players of the rank test questions (Task 2) among the Task 1 test units? Label-free.

Own-side style prototype (two symmetry-trained all-players encoders, mean of unit game embeddings per encoder,
concatenated) of every Task 2 question (one colour, 5-20 games) against the same-colour prototype of every Task 1
unit (candidate: 10 games of mixed colour; question: 1-5 games).
Reference built to the same shape on players the leave-dev-out encoders never saw: a one-colour question of 5-20 games
against 'candidates' of 10 OTHER games of mixed colour, one per player, the true player's candidate among them.
Positive control inside Task 1: its own questions against its own candidates (the Task 1 task itself)."""
import os, sys
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid
HERE = os.path.dirname(os.path.abspath(__file__))
q = lambda x: np.round(np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]), 3)

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)

def protos(mm, groups):
    """groups: list of row arrays (may be empty) -> [len, D] (zero row for an empty group)."""
    out = np.zeros((len(groups), sum(m.shape[1] for m in mm)), np.float32)
    for i, r in enumerate(groups):
        if len(r):
            out[i] = np.concatenate([unit(unit(np.asarray(m[np.sort(r)], np.float32)).mean(0)) for m in mm]) / np.sqrt(len(mm))
    return out

def nearest(Q, P, valid):
    S = Q @ P.T
    S[:, ~valid] = -1
    arg = S.argmax(1); srt = np.sort(S, 1)
    return srt[:, -1], srt[:, -1] - srt[:, -2], arg, S

rng = np.random.default_rng(0)
# ------------------------------------------------------------------ reference on never-seen training players
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize(); is_b = (g['color'] == 'B').to_numpy(); hdv = g['hd'].to_numpy()
XR = ['sid_xdev_d20_sym', 'sid_xdev_w192_sym']
cls = set(open('data/sid/%s/classes.txt' % XR[0], encoding='utf8').read().split())
out_cls = np.array([p not in cls for p in players])
order = np.argsort(pid, kind='stable'); s0 = np.searchsorted(pid[order], np.arange(len(players))); s1 = np.searchsorted(pid[order], np.arange(len(players)), side='right')
mmr = [np.load('data/sid/%s/emb_train_own.npy' % r, mmap_mode='r') for r in XR]
SZ = (5, 10, 15, 20)
QG, QB, CB, CW = [], [], [], []
for T in np.where(out_cls)[0]:
    gt = order[s0[T]:s1[T]]; gt = gt[hdv[gt] <= 1]
    gb, gw = gt[is_b[gt]], gt[~is_b[gt]]
    black = len(gb) >= len(gw); a = gb if black else gw
    if len(a) < 5 or len(gt) < 20: continue
    n = int(rng.choice([s for s in SZ if s <= len(a) and len(gt) - s >= 10]) if any(s <= len(a) and len(gt) - s >= 10 for s in SZ) else 0)
    if not n: continue
    qg = rng.choice(a, n, replace=False); rest = np.setdiff1d(gt, qg); cg = rng.choice(rest, 10, replace=False)
    QG.append(qg); QB.append(black); CB.append(cg[is_b[cg]]); CW.append(cg[~is_b[cg]])
QB = np.array(QB)
EQ = protos(mmr, QG); PB, PW = protos(mmr, CB), protos(mmr, CW)
vb = np.array([len(x) >= 1 for x in CB]); vw = np.array([len(x) >= 1 for x in CW])
best = np.zeros(len(QG)); gap = np.zeros(len(QG)); arg = np.zeros(len(QG), int); true = np.zeros(len(QG)); nsame = np.zeros(len(QG), int)
for colour, P, v, C_ in ((True, PB, vb, CB), (False, PW, vw, CW)):
    m = QB == colour
    b_, g_, a_, S = nearest(EQ[m], P, v)
    best[m], gap[m], arg[m] = b_, g_, a_
    true[m] = S[np.arange(m.sum()), np.flatnonzero(m)]
    nsame[m] = np.array([len(C_[i]) for i in np.flatnonzero(m)])
has = nsame >= 1
hit = (arg == np.arange(len(QG))) & has
Sd = None
print('REFERENCE (never-seen players, %d; pool = their %d candidates of 10 games): the true candidate has a same-colour game for %.3f' % (len(QG), len(QG), has.mean()))
print('  true candidate is the nearest: %.3f (of those with a same-colour game %.3f) | by same-colour games in the candidate 1-2 / 3-4 / 5-6 / 7+: %s' % (
    hit.mean(), hit[has].mean(), ' / '.join('%.3f' % hit[(nsame >= lo) & (nsame <= hi)].mean() for lo, hi in ((1, 2), (3, 4), (5, 6), (7, 10)))))
print('  cosine to the true candidate %s' % q(true[has]))
wrong_best = np.where(hit, np.nan, best)
print('  best cosine %s | gap best-second %s' % (q(best), q(gap)))
print('  best cosine when the best is NOT the true candidate %s | gap then %s' % (q(best[~hit]), q(gap[~hit])))
print('  gap when the best IS the true candidate %s' % q(gap[hit]))
# ------------------------------------------------------------------ Task 2 questions against Task 1 units
t2 = oppid.load_test()[0]; q2, qn2 = t2['question_id'].factorize(); col2 = (t2.groupby(q2)['color'].first().to_numpy() == 'B')
mm2 = [np.load('data/sid/%s/emb_test_own.npy' % r, mmap_mode='r') for r in ('sid_all_d20_sym', 'sid_all_w192_sym')]
E2 = protos(mm2, [np.where(q2 == i)[0] for i in range(len(qn2))])
t1 = pd.read_csv('data/t1test2/test_games.csv'); gm = pd.read_csv('data/t1test2/game_map.csv')
assert (t1.gid.to_numpy() == gm.gid.to_numpy()).all()
mm1 = [np.load('data/t1test2/sid/%s/emb_test_own.npy' % r, mmap_mode='r') for r in ('sid_all_d20_sym', 'sid_all_w192_sym')]
u, un = gm['id'].factorize(); kind = gm.groupby(u)['kind'].first().to_numpy(); uset = gm.groupby(u)['set'].first().to_numpy()
b1 = (t1['color'] == 'B').to_numpy()
UB = [np.where((u == i) & b1)[0] for i in range(len(un))]; UW = [np.where((u == i) & ~b1)[0] for i in range(len(un))]
P1B, P1W = protos(mm1, UB), protos(mm1, UW)
nB = np.array([len(x) for x in UB]); nW = np.array([len(x) for x in UW])
cand = kind == 'candidate'
def match(E, colb, mask_units, tag, self_idx=None):
    best = np.zeros(len(E)); gap = np.zeros(len(E)); arg = np.zeros(len(E), int)
    for colour, P, nn_ in ((True, P1B, nB), (False, P1W, nW)):
        m = colb == colour
        if not m.any(): continue
        v = mask_units & (nn_ >= 1)
        b_, g_, a_, _ = nearest(E[m], P, v)
        best[m], gap[m], arg[m] = b_, g_, a_
    print('%s: best cosine %s | gap %s' % (tag, q(best), q(gap)), flush=True)
    return best, gap, arg
b2, g2, a2 = match(E2, col2, cand, 'TASK 2 questions (800) -> Task 1 candidates (1,200)')
for thr in (np.quantile(gap[~hit], 0.95), np.quantile(gap[~hit], 0.99)):
    print('  gap above %.3f: Task 2 questions %.3f | reference: true-nearest %.3f, wrong-nearest %.3f' % (thr, (g2 >= thr).mean(), (gap[hit] >= thr).mean(), (gap[~hit] >= thr).mean()))
for thr in (np.quantile(best[~hit], 0.95), np.quantile(best[~hit], 0.99)):
    print('  best cosine above %.3f: Task 2 questions %.3f | reference: true-nearest %.3f, wrong-nearest %.3f' % (thr, (b2 >= thr).mean(), (best[hit] >= thr).mean(), (best[~hit] >= thr).mean()))
# positive control: Task 1 questions (one prototype per colour present; use the colour with more games) against Task 1 candidates
qi = np.flatnonzero(kind == 'question')
qcol = nB[qi] >= nW[qi]
EQ1 = np.where(qcol[:, None], P1B[qi], P1W[qi])
bq, gq, aq = match(EQ1, qcol, cand, 'Task 1 questions (800, 1-5 games) -> Task 1 candidates (their own task)')
same_set = uset[aq] == uset[qi]
print('  nearest candidate is in the question\'s own set (pub2 / priv2): %.3f (chance 0.5)' % same_set.mean())
np.savez(os.path.join(HERE, 'link.npz'), qn2=qn2.to_numpy().astype('U16'), best=b2, gap=g2, unit=un.to_numpy().astype('U16')[a2], ref_gap_hit=gap[hit], ref_gap_miss=gap[~hit], ref_best_hit=best[hit], ref_best_miss=best[~hit])
top = np.argsort(-g2)[:25]
print('largest gaps: Task 2 question, Task 1 candidate, cosine, gap, question games, same-colour games in the candidate')
for i in top:
    print('  %s %s %.3f %.3f %2d %d' % (qn2[i], un[a2[i]], b2[i], g2[i], (q2 == i).sum(), (nB if col2[i] else nW)[a2[i]]))
