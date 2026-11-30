"""Label-free comparison of the two views (stack, direction A) on calib / dev / test: how far apart are their level
estimates, by question size? (labels are read only for the 'true error' columns on calib / dev; nothing is chosen)"""
import os, sys, json
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
sys.path.insert(0, os.path.join(R, 'logs', 'trials', 'rank-030-prior-shift'))
import r30
np.set_printoptions(linewidth=200, precision=3, suppress=True)
lev = np.arange(10)
def mean_level(lp):
    p = np.exp(r30.lsm(lp)); return p @ lev, np.sqrt(np.maximum(p @ lev**2 - (p @ lev)**2, 0))
for name in ('calib', 'dev', 'test'):
    d = r30.load(name)
    s, a, n = d['s'], d['a'], d['n']
    ms, ss = mean_level(s); ma, sa = mean_level(a)
    inf = (a.max(-1) - a.min(-1)) >= 4
    print('\n%s: questions %d, informative A share %.3f' % (name, n.size, inf.mean()))
    for k in (5, 10, 15, 20):
        m = (n == k) & inf
        row = '  n=%2d inf share %.3f | sd(A - stack) %.3f  mean %+.3f | posterior sd stack %.3f A %.3f' % (
            k, inf[n == k].mean(), (ma - ms)[m].std(), (ma - ms)[m].mean(), ss[m].mean(), sa[m].mean())
        if 'lab' in d:
            row += ' | true rmse stack %.3f A %.3f corr(err) %.3f' % (np.sqrt(((ms - d['lab'])[m] ** 2).mean()), np.sqrt(((ma - d['lab'])[m] ** 2).mean()),
                                                                 np.corrcoef((ms - d['lab'])[m], (ma - d['lab'])[m])[0, 1])
        print(row)
    if name == 'test':
        pub = np.array([q.startswith('pub') for q in d['qid']])
        for tag, mm in (('public', pub), ('private', ~pub)):
            m = mm & inf
            print('  %s: inf share %.3f sd(A - stack) %.3f mean %+.3f' % (tag, inf[mm].mean(), (ma - ms)[m].std(), (ma - ms)[m].mean()))
    # share of questions where the two views' argmax differ by >= 2 levels
    da = np.abs(s.argmax(-1) - a.argmax(-1))
    print('  argmax(stack) vs argmax(A) on informative: same %.3f, one apart %.3f, two or more %.3f' % ((da[inf] == 0).mean(), (da[inf] == 1).mean(), (da[inf] >= 2).mean()))
