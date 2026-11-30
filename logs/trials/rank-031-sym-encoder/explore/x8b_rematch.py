"""Are a question player's OTHER games in the training files? Label-free presence test.

If the question player T met a labelled player X (confidently recognised opponent in a question game), X's own file
often holds further games against T (rematches). So: match T's prototype (mean own-side embedding of the question)
against the anonymous sides in X's file, and against the file of a control player X' (same level as X, random).
Presence of T's games in training shows as an excess of strong matches in X's files over the control files.
dev (leave-dev-out encoders; dev players' games ARE in other training files) is the positive control; test is the question.
Identity only; the level of X is used only to pick the control file. No label of T is read."""
import os, sys
import numpy as np, pandas as pd
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
os.environ['IDPIPE_TAG'] = '_e2dp'; os.environ['IDPIPE_FIT'] = 'e2dp'
import idpipe, oppid, evalkit as ek
rng = np.random.default_rng(0)
P, PB = idpipe._load_params()

def run(cfg, runs, setname):
    os.environ['IDPIPE_RUNS'] = '%s:%s' % (cfg, ','.join(runs))
    X = idpipe.Ctx(cfg)
    N = X.N
    lab = X.load('idc_lab_%s.npz' % setname)
    p, pn = idpipe.lab_probs(lab['idx'][:, :12], lab['val'][:, :12], P['a'], P['c0'])
    rows = lab['rows']
    conf = p[:, 0] >= 0.8
    top = lab['idx'][:, 0]
    pos_of = {int(r): i for i, r in enumerate(rows)}
    if setname == 'test':
        tg = X.tg.sort_values(['question_id', 'k'])
        qs = [(q, N + grp['gid'].to_numpy(np.int64), (grp['color'].iloc[0] == 'B')) for q, grp in tg.groupby('question_id', sort=False)]
    else:
        d = ek.make_draws(setname, R=200)
        g0, g1 = d['goff'][0], d['goff'][1]
        gids = d['gids'][g0:g1]; off = np.concatenate([[0], np.cumsum(d['n'][0])])
        qs = [(d['pid'][0][i], gids[off[i]:off[i + 1]], bool(X.is_b[gids[off[i]]])) for i in range(len(d['n'][0]))]
    own_e = [np.load(os.path.join(R, 'data', 'sid', r, 'emb_%s_own.npy' % ('test' if setname == 'test' else 'train')), mmap_mode='r') for r in runs]
    opp_e = [np.load(os.path.join(R, 'data', 'sid', r, 'emb_train_opp.npy'), mmap_mode='r') for r in runs]
    # pool-B sides by owner; the anonymous side has the colour opposite to the owner's
    poolB = X.poolB[X.hd[X.poolB] <= 1]
    order = poolB[np.argsort(X.pid[poolB], kind='stable')]
    op = X.pid[order]
    s0 = np.searchsorted(op, np.arange(len(X.players))); s1 = np.searchsorted(op, np.arange(len(X.players)), side='right')
    fsize = s1 - s0
    # centring vector and null sample per anonymous-side colour
    null_rows = {True: None, False: None}
    for tb in (True, False):                       # tb: question player is black -> anonymous sides that are black = owner white
        cand = poolB[X.is_b[poolB] != tb]
        null_rows[tb] = np.sort(rng.choice(cand, 20000, replace=False))
    mu = [np.asarray(e[np.sort(rng.choice(poolB, 20000, replace=False))], np.float32).mean(0) for e in opp_e]
    def cen(a, m):
        a = np.asarray(a, np.float32) - m; return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-9)
    nullE = {tb: [cen(e[null_rows[tb]], m) for e, m in zip(opp_e, mu)] for tb in (True, False)}
    by_level = {l: np.flatnonzero((X.plevel == l) & X.gal_player & (fsize >= 20)) for l in range(10)}
    res = []
    for qi, (qid, ggs, tb) in enumerate(qs):
        E_own = [np.asarray(e[(ggs - N) if setname == 'test' else ggs], np.float32) for e in own_e]     # [n, 256] per run, question order
        tops = np.array([top[pos_of[int(gg)]] if conf[pos_of[int(gg)]] else -1 for gg in ggs])
        for xp in np.unique(tops[tops >= 0]):
            keep = tops != xp                                   # prototype WITHOUT the games against X
            if keep.sum() < 3: continue
            protos = [cen(E[keep].mean(0, keepdims=True), m)[0] for E, m in zip(E_own, mu)]
            null = sum(En @ pr for En, pr in zip(nullE[tb], protos)) / len(protos)
            nm, ns = null.mean(), null.std()
            thr3, thr4 = np.quantile(null, 1 - 1e-3), null.max()
            fx = order[s0[xp]:s1[xp]]; fx = fx[X.is_b[fx] != tb]
            if len(fx) < 10: continue
            ctrl = by_level[X.plevel[xp]]; ctrl = ctrl[ctrl != xp]
            for _ in range(50):
                xc = int(rng.choice(ctrl))
                fc = order[s0[xc]:s1[xc]]; fc = fc[X.is_b[fc] != tb]
                if len(fc) >= 0.5 * len(fx): break
            else:
                continue
            m_ = min(len(fx), len(fc))
            out = []
            for fr in (rng.choice(fx, m_, replace=False), rng.choice(fc, m_, replace=False)):
                fr = np.sort(fr)
                sc = sum(cen(e[fr], m) @ pr for e, m, pr in zip(opp_e, mu, protos)) / len(protos)
                out.append((len(fr), float((sc.max() - nm) / ns), int((sc > thr3).sum()), int((sc > thr4).sum())))
            res.append((qi, len(ggs)) + out[0] + out[1])
    r = np.array(res, float)
    print('\n%s (%s, runs %s): questions %d, (question, recognised opponent) pairs %d' % (setname, cfg, runs, len(qs), len(r)))
    print('  file sizes (anonymous sides of the right colour): X %.0f, control %.0f' % (r[:, 2].mean(), r[:, 6].mean()))
    # normalise hit counts per 100 candidate sides
    for name, c3, c4, cz, cn in (('X file      ', 4, 5, 3, 2), ('control file', 8, 9, 7, 6)):
        print('  %s: sides above FMR 1e-3 per 1000 sides %.2f | above the best of 20,000 null sides per 1000 sides %.3f | pairs with any hit(1e-3) %.3f, any hit(best-null) %.4f | mean max z %.2f' % (
            name, 1000 * r[:, c3].sum() / r[:, cn].sum(), 1000 * r[:, c4].sum() / r[:, cn].sum(), (r[:, c3] > 0).mean(), (r[:, c4] > 0).mean(), r[:, cz].mean()))
    for k in (5, 10, 15, 20):
        m = r[:, 1] == k
        if m.sum(): print('    n=%2d pairs %4d | any best-null hit: X %.4f control %.4f | hits(1e-3) per 1000: X %.2f control %.2f' % (k, m.sum(), (r[m, 5] > 0).mean(), (r[m, 9] > 0).mean(), 1000 * r[m, 4].sum() / r[m, 2].sum(), 1000 * r[m, 8].sum() / r[m, 6].sum()))
    return r

a = run('xdev', ['sid_xdev_d20', 'sid_xdev_w192'], 'dev')
b = run('all', ['sid_all_d20', 'sid_all_w192'], 'test')
np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'x8b_rematch.npz'), dev=a, test=b)
