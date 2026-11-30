"""Calib (C6 weights from dev): when the answer is wrong, which view was right? And an oracle bound for arbitration.
Analysis only; reads calib labels; nothing is fitted or chosen."""
import os, sys, json
import numpy as np
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
sys.path.insert(0, os.path.join(R, 'logs', 'trials', 'rank-030-prior-shift'))
import r30, evalkit as ek
d = r30.load('calib')
w = json.load(open(os.path.join(R, 'logs/trials/rank-030-prior-shift/r30_weights.json')))['dev']
s, a, lab, n = d['s'], d['a'], d['lab'], d['n']
z = w[0] * s + w[1] * a
dec = lambda x: np.stack([ek.decode_expscore(x[r]) for r in range(r30.R8)])
sc = lambda ans: np.stack([ek.per_question_score(ans[r], lab[r]) for r in range(r30.R8)])
az, as_, aa = dec(z), dec(s), dec(a)
print('scores: combined %.4f | stack alone %.4f | A alone %.4f' % (sc(az).mean(), sc(as_).mean(), sc(aa).mean()))
ok_z, ok_s, ok_a = az == lab, as_ == lab, aa == lab
print('exact: combined %.3f stack %.3f A %.3f' % (ok_z.mean(), ok_s.mean(), ok_a.mean()))
print('among combined-wrong questions (%.3f of all): stack right %.3f | A right %.3f | both wrong %.3f | both wrong and agreeing %.3f' % (
    (~ok_z).mean(), (ok_s & ~ok_z).mean() / (~ok_z).mean(), (ok_a & ~ok_z).mean() / (~ok_z).mean(), (~ok_s & ~ok_a & ~ok_z).mean() / (~ok_z).mean(),
    ((as_ == aa) & ~ok_s & ~ok_z).mean() / (~ok_z).mean()))
# oracle arbitration: if we could always pick the better of (combined, stack, A)
best = np.maximum(np.maximum(sc(az), sc(as_)), sc(aa))
print('oracle pick among the three answers: %.4f' % best.mean())
# is the truth inside the combined posterior's top two?
p = np.exp(r30.lsm(z)); top2 = np.argsort(-p, -1)[..., :2]
in2 = (top2 == lab[..., None]).any(-1)
print('truth is the top-1 %.3f, in the top-2 %.3f of the combined posterior; mean p(truth) %.3f; when wrong: p(answer) %.3f vs p(truth) %.3f' % (
    ok_z.mean(), in2.mean(), np.take_along_axis(p, lab[..., None], -1).mean(),
    np.take_along_axis(p, az[..., None], -1)[..., 0][~ok_z].mean(), np.take_along_axis(p, lab[..., None], -1)[..., 0][~ok_z].mean()))
# by margin between top-1 and top-2 probability
mar = np.sort(p, -1)[..., -1] - np.sort(p, -1)[..., -2]
for lo, hi in ((0, .1), (.1, .25), (.25, .5), (.5, 1.01)):
    m = (mar >= lo) & (mar < hi)
    print('  margin [%.2f, %.2f): share %.3f, exact %.3f, score %.3f' % (lo, hi, m.mean(), ok_z[m].mean(), sc(az)[m].mean()))
# per-player consistency: do the same players get the same wrong answer across draws (bias) or does it vary (noise)?
pid = d['pid']
import collections
by = collections.defaultdict(list)
err = (az - lab)
for r in range(r30.R8):
    for q in range(lab.shape[1]):
        by[pid[r, q]].append(err[r, q])
m_ = np.array([np.mean(v) for v in by.values()]); v_ = np.array([np.var(v) for v in by.values()])
print('signed error per player over the 8 draws: between-player variance of the mean %.3f, mean within-player variance %.3f' % (m_.var(), v_.mean()))
always = np.mean([len(set(v)) == 1 and v[0] != 0 for v in by.values()]); never = np.mean([all(x == 0 for x in v) for v in by.values()])
print('players always wrong in the same way in all their draws %.3f | always right %.3f | mixed %.3f' % (always, never, 1 - always - never))
