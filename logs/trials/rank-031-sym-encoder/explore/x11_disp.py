"""Label-free: are the recognised opponents of one question closer to each other in level on test than on dev / calib?
(If test questions are compact in time, pairing inside a question is tighter than the table fitted on whole files.)
Confident recognitions (p >= 0.8), even games only, questions with >= 2 such opponents (distinct players)."""
import os, sys
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'
import idpipe, evalkit as ek, stacker
P, PB = idpipe._load_params()
rng = np.random.default_rng(0)
out = {}
for cfg, s, runs in (('val', 'calib', 'sid_val_d20,sid_val_w192'), ('xdev', 'dev', 'sid_xdev_d20,sid_xdev_w192'), ('all', 'test', 'sid_all_d20,sid_all_w192')):
    os.environ['IDPIPE_RUNS'] = '%s:%s' % (cfg, runs)
    X = idpipe.Ctx(cfg)
    lab = X.load('idc_lab_%s.npz' % s)
    p, pn = idpipe.lab_probs(lab['idx'][:, :12], lab['val'][:, :12], P['a'], P['c0'])
    rows = lab['rows']; pos = {int(r): i for i, r in enumerate(rows)}
    if s == 'test':
        tg = X.tg.sort_values(['question_id', 'k'])
        hd = dict(zip(X.N + tg['gid'].to_numpy(), tg['hd'].to_numpy()))
        qs = [(X.N + g['gid'].to_numpy(np.int64)) for _, g in tg.groupby('question_id', sort=False)]
        even = lambda r: hd[int(r)] == 0
    else:
        d = X.draws(s, 8)
        qs = []
        for r in range(8):
            g0 = d['goff'][r]; off = np.concatenate([[0], np.cumsum(d['n'][r])]) + g0
            qs += [d['gids'][off[i]:off[i + 1]] for i in range(len(d['n'][r]))]
        even = lambda r: X.hd[int(r)] == 0
    res = []
    for gg in qs:
        who, lev = [], []
        for r in gg:
            i = pos[int(r)]
            if p[i, 0] >= 0.8 and even(r):
                who.append(int(lab['idx'][i, 0])); lev.append(int(X.plevel[lab['idx'][i, 0]]))
        if len(set(who)) >= 2:
            u = {}
            for w, l in zip(who, lev): u[w] = l
            l = np.array(list(u.values()), float)
            D = np.abs(l[:, None] - l[None, :])[np.triu_indices(len(l), 1)]
            res.append((len(gg), len(l), D.mean(), (D == 0).mean(), (D >= 2).mean(), len(who) - len(u)))
    r = np.array(res)
    out[s] = r
    print('%s: questions with >= 2 confidently recognised even-game opponents: %d of %d' % (s, len(r), len(qs)))
    print('   mean |level difference| between two recognised opponents of one question %.3f | same level %.3f | two or more apart %.3f | repeat opponents per question %.3f' % (
        r[:, 2].mean(), r[:, 3].mean(), r[:, 4].mean(), r[:, 5].mean()))
    for k in (5, 10, 15, 20):
        m = r[:, 0] == k
        if m.sum() > 5:
            print('     n=%2d: %4d questions, mean |diff| %.3f +- %.3f, same %.3f' % (k, m.sum(), r[m, 2].mean(), r[m, 2].std() / np.sqrt(m.sum()), r[m, 3].mean()))
