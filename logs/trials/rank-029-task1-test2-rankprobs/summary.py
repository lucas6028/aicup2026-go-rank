"""rank-029: label-free checks of the two output files (no labels exist for these units; dev / holdout not read).

    python -X utf8 summary.py > summary.txt

1. argmax level counts per version (all units, candidates, questions); A-B argmax agreement; mean max probability
   by unit type (candidates; questions with 1 / 2 / 3 / 5 games)
2. version B: share of games whose opponent side is recognised (top identity p > 0.5, the threshold of the rank-020 /
   rank-024 logs) and mean 1 - P(nobody), candidates' games vs questions' games
3. how far the new units sit from the setting the stack is known to handle: question-feature shift against the 800
   Task 2 test questions (in their SD units) by unit size, and Task 2 test mean max probability for reference
4. self-consistency inside candidates (label-free): the stack / stack x A posterior of 1, 2, 3, 5 games of one
   candidate (games 1..n) against the same candidate's 10-game argmax
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rankprobs as rp  # noqa: E402

LV = rp.LEVELS
A = pd.read_csv(os.path.join(rp.RESULTS, 'task1_test2_rank_probs_stack.csv'))
B = pd.read_csv(os.path.join(rp.RESULTS, 'task1_test2_rank_probs_full.csv'))
assert (A['id'] == B['id']).all()
pa, pb = A[rp.PCOLS].to_numpy(), B[rp.PCOLS].to_numpy()
aa, ab = pa.argmax(1), pb.argmax(1)
grp = np.where(A['kind'] == 'candidate', 'candidates (10 games)', 'questions, ' + A['n_games'].astype(str) + ' game(s)')
order = ['candidates (10 games)'] + ['questions, %d game(s)' % k for k in (1, 2, 3, 5)]

print('## 1. Most likely level (argmax), units per level\n')
print('| version | units | ' + ' | '.join(LV) + ' |')
print('|---|---|' + '---|' * len(LV))
for name, am in (('A stack', aa), ('B full', ab)):
    for sub, m in (('all', np.ones(len(A), bool)), ('candidates', A['kind'].eq('candidate').to_numpy()),
                   ('questions', A['kind'].eq('question').to_numpy())):
        c = np.bincount(am[m], minlength=10)
        print('| %s | %s (%d) | %s |' % (name, sub, m.sum(), ' | '.join(str(x) for x in c)))
print('\nArgmax agreement A vs B: all %.3f' % (aa == ab).mean() + ''.join(
    ' | %s %.3f' % (g, (aa == ab)[grp == g].mean()) for g in order))
print('Argmax differs by more than one level: %.3f' % (np.abs(aa - ab) > 1).mean())
print('\n| unit type | n | mean max p, A | mean max p, B | mean expected level A | B | mean abs(E_B - E_A) |')
print('|---|---|---|---|---|---|---|')
ea, eb = pa @ np.arange(10), pb @ np.arange(10)
for g in order:
    m = grp == g
    print('| %s | %d | %.3f | %.3f | %.2f | %.2f | %.2f |' % (g, m.sum(), pa[m].max(1).mean(), pb[m].max(1).mean(),
                                                            ea[m].mean(), eb[m].mean(), np.abs(eb - ea)[m].mean()))

print('\n## 2. Version B: opponent recognition per game\n')
ge = np.load(os.path.join(rp.NEW, 'oppid', 'game_evidence_A.npz'), allow_pickle=True)
gm = pd.read_csv(os.path.join(rp.NEW, 'game_map.csv')).set_index('gid')
kind = gm.loc[ge['gid'], 'kind'].to_numpy()
print('| games of | games | top p > 0.5 | top p > 0.9 | mean 1 - P(nobody) |')
print('|---|---|---|---|---|')
for k in ('candidate', 'question'):
    m = kind == k
    print('| %ss | %d | %.3f | %.3f | %.3f |' % (k, m.sum(), (ge['p_top'][m] > 0.5).mean(), (ge['p_top'][m] > 0.9).mean(),
                                               1 - ge['p_none'][m].mean()))
print('(Task 2 test, S018 run: top p > 0.5 on 0.146 of the opponent sides; dev 0.157, holdout 0.161.)')
un = pd.read_csv(os.path.join(rp.NEW, 'units.csv'))
qid = ge['qid'].astype(str)
rec = pd.Series(ge['p_top'] > 0.5).groupby(qid).sum().reindex(un['id']).fillna(0).to_numpy()
print('Units with at least one recognised opponent: ' + ' | '.join(
    '%s %.3f' % (g, (rec[grp == g] > 0).mean()) for g in order))

print('\n## 3. Distance from the fitted range\n')
z = np.load(os.path.join(rp.NEW, 'final_posteriors.npz'), allow_pickle=True)
X, names = z['X'], [str(x) for x in z['names']]
st, m = rp.load_stack()
qi, tgids, nq = st.test_questions()                     # reference: the Task 2 test questions (5-20 games, one colour)
XT, _ = st.features(m['sources'], 'test', tgids, nq)
mu, sd = XT.mean(0), np.maximum(XT.std(0), 1e-12)
print('Reference = the 800 Task 2 test questions (5 / 10 / 15 / 20 games, one colour each; the stack was fitted on')
print('dev + calib draws of the same shape). z = (mean feature of the unit group - Task 2 test mean) / Task 2 test SD.\n')
print('| unit type | ln_n (z) | cnn:sd (z) | permove:sd (z) | features with abs(z) > 1 (of %d) | largest abs(z) |' % len(names))
print('|---|---|---|---|---|---|')
for g in order:
    mm = grp == g
    zz = (X[mm].mean(0) - mu) / sd
    top = np.argsort(-np.abs(zz))[:3]
    print('| %s | %+.2f | %+.2f | %+.2f | %d | %s |' % (g, zz[names.index('n:ln_n')], zz[names.index('cnn:sd')],
                                                     zz[names.index('permove:sd')], (np.abs(zz) > 1).sum(),
                                                     ', '.join('%s %+.1f' % (names[i], zz[i]) for i in top)))
tq = np.load(os.path.join(rp.DATA, 'stack', 'test_qlogp_l1_ord_tau_full_20261110.npz'))
assert (tq['qid'] == qi.question_id.to_numpy()).all()
print('\nReference, Task 2 test (stack alone), mean max p by question size: ' + ' | '.join(
    'n=%d %.3f' % (k, np.exp(tq['logp'])[nq == k].max(1).mean()) for k in (5, 10, 15, 20)))

print('\nBoard orientation (rank-010 / rank-023: HD[1] games are often recorded in an unusual orientation; the encoders,')
print('the NB opening tokens and permove see orientation). Quadrant of black\'s first move (0 = upper right, the usual):')
import go_data  # noqa: E402
import preprocess as pp  # noqa: E402
print('| games | HD | n | ' + ' | '.join('quad %d' % q for q in range(4)) + ' | on a centre line |')
print('|---|---|---|---|---|---|---|---|')
tr = pd.read_csv(os.path.join(rp.DATA, 'train_games.csv'), usecols=['gid', 'color', 'n_moves', 'start'])
tr = tr.iloc[np.sort(np.random.default_rng(0).choice(len(tr), 30000, replace=False))].reset_index(drop=True)
tr['hd'] = tr['gid'].map(pd.read_csv(os.path.join(rp.DATA, 'train_hd.csv')).set_index('gid')['hd'])
for label, kind, ddir, g in (('training (30,000 sampled)', 'train', rp.DATA, tr),
                             ('Task 2 test', 'test', rp.DATA, pd.read_csv(os.path.join(rp.DATA, 'test_games.csv'))),
                             ('Task 1 test2 (this set)', 'test', rp.NEW, pd.read_csv(os.path.join(rp.NEW, 'test_games.csv')))):
    orig = pp.GameStore
    pp.GameStore = lambda k, d=ddir: go_data.GameStore(k, d)
    try:
        q = pp._game_stats(kind, g)['b_first_quad'].to_numpy().astype(int)
    finally:
        pp.GameStore = orig
    for h in (0, 1):
        mm = g['hd'].to_numpy() == h
        c = np.bincount(q[mm], minlength=5) / max(mm.sum(), 1)
        print('| %s | %d | %d | %s |' % (label, h, mm.sum(), ' | '.join('%.3f' % x for x in c)))

print('\n## 4. Self-consistency inside candidates (label-free)\n')
rep = rp.point_sources_to_new_set(st, m)
cand = un[un['kind'] == 'candidate'].reset_index(drop=True)
tg = pd.read_csv(os.path.join(rp.NEW, 'test_games.csv'), usecols=['gid', 'question_id', 'k'])
g10 = tg.sort_values(['question_id', 'k']).groupby('question_id')['gid'].apply(np.array).loc[cand['id']]
full_a = aa[A['kind'].eq('candidate').to_numpy()]
full_b = ab[A['kind'].eq('candidate').to_numpy()]
gl = pd.DataFrame(ge['gl'], index=ge['gid'])
print('| games used (first n of 10) | A: argmax = own 10-game argmax | within one level | B: argmax = own 10-game argmax | within one level |')
print('|---|---|---|---|---|')
for k in (1, 2, 3, 5):
    gids = np.concatenate([g[:k] for g in g10])
    n = np.full(len(cand), k)
    lp, _, _ = rp.stack_logp(st, m, 't1test2', gids, n)
    lla = gl.loc[gids].to_numpy().reshape(len(cand), k, 10).sum(1)
    sa, sb = lp.argmax(1), (rp.lsm(lp) + lla).argmax(1)
    print('| %d | %.3f | %.3f | %.3f | %.3f |' % (k, (sa == full_a).mean(), (np.abs(sa - full_a) <= 1).mean(),
                                                 (sb == full_b).mean(), (np.abs(sb - full_b) <= 1).mean()))
print('(Agreement with the same pipeline on more games of the same player; it measures stability, not accuracy.)')
