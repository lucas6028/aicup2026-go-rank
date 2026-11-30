"""Contract check for the L1 (maxVisits = 8) engine features, data/engine8/engine8_{dev,holdout,calib,test}.npz (A12).

Checks (exit code 1 if any fails):
  1 coverage: every gid of the split (dev/holdout core via pools_v2.csv, calib via data/humansl/calib_pool.csv, test = all 10,000)
    is present exactly once, in the split's own order
  2 schema: feat float32 [N,20], feat_names == rank-018's, no NaN/inf, own/opp n_scored >= 20, visits == 8, shrunk False
  3 gate signs: mean black-view lead change < 0 on black moves and > 0 on white moves; own and opp mean loss > 0; own top-1 > 0.15
  4 cross-split mean-loss agreement: split means of own and opp loss_mean within 6% of the all-split mean
  5 the 300 A11 pilot games: loss_mean / loss_median / frac_gt3 vs the PC pilot (pilot_a11/v8_chunk*.npz), correlation >= 0.95
    (calib only, needs the pilot files)
  6 data/engine8/engine8_<split>_moves.npz: schema, ranges, finite, per-game consistency with feat
  info: 1-visit vs 8-visit loss_mean correlation per split (data/engine/), mean losses

    python -X utf8 src/engine8_check.py [--dir data/engine8] [--splits dev,holdout,calib,test]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_feats as ef   # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser()
ap.add_argument('--dir', default=os.path.join(ROOT, 'data', 'engine8'))
ap.add_argument('--splits', default='dev,holdout,calib,test')
ap.add_argument('--smd', action='store_true', help='A13.1: label-free dev-vs-holdout |SMD| of feat and per-game moves means, 8 visits vs 1 visit; then exit')
ap.add_argument('--pilot', default=os.path.join(ROOT, 'logs/trials/rank-018-engine-pointloss/pilot_a11'))
args = ap.parse_args()
fails = []


def smd_check():
    """A13.1 (+ scope addendum): |SMD| = |mean_dev - mean_ho| / pooled sd, per game; engine8 may not exceed the 1-visit value by > 0.05."""
    d8, d1 = os.path.join(ROOT, 'data/engine8'), os.path.join(ROOT, 'data/engine')

    def moves_means(path):
        m = np.load(path)
        n = int(m['row'].max()) + 1 if len(m['gid']) == 0 else len(m['gid'])
        out = {}
        for role, own in (('own', 1), ('opp', 0)):
            sel = m['own'] == own
            for nm in ('ploss', 'wrloss', 'logp', 'top1'):
                v = m[nm].astype(np.float64)
                ok = sel & (v >= 0 if nm == 'top1' else np.isfinite(v))
                cnt = np.bincount(m['row'][ok], minlength=n)
                sm = np.bincount(m['row'][ok], weights=v[ok], minlength=n)
                out['%s_%s_mean' % (role, nm)] = np.where(cnt > 0, sm / np.maximum(cnt, 1), np.nan)
        return out

    def smd(a, b):
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        return abs(a.mean() - b.mean()) / sd if sd > 0 else 0.0

    rows, bad = [], []
    for tag, sub in (('feat', 'engine'), ('moves', 'engine')):
        pass
    f8 = {sp: np.load(os.path.join(d8, 'engine8_%s.npz' % sp)) for sp in ('dev', 'holdout')}
    f1 = {sp: np.load(os.path.join(d1, 'engine_%s.npz' % sp)) for sp in ('dev', 'holdout')}
    names = [str(x) for x in f8['dev']['feat_names']]
    for k, nm in enumerate(names):
        rows.append(('feat:' + nm, smd(f1['dev']['feat'][:, k], f1['holdout']['feat'][:, k]), smd(f8['dev']['feat'][:, k], f8['holdout']['feat'][:, k])))
    m8 = {sp: moves_means(os.path.join(d8, 'engine8_%s_moves.npz' % sp)) for sp in ('dev', 'holdout')}
    m1 = {sp: moves_means(os.path.join(d1, 'engine_%s_moves.npz' % sp)) for sp in ('dev', 'holdout')}
    for nm in m8['dev']:
        rows.append(('moves:' + nm, smd(m1['dev'][nm], m1['holdout'][nm]), smd(m8['dev'][nm], m8['holdout'][nm])))
    print('%-28s %9s %9s %8s' % ('feature', '|SMD|_1', '|SMD|_8', 'diff'))
    for nm, a, b in rows:
        flag = ' <-- FAIL' if b - a > 0.05 else ''
        print('%-28s %9.4f %9.4f %+8.4f%s' % (nm, a, b, b - a, flag))
        if b - a > 0.05:
            bad.append(nm)
    for sp in ('calib', 'dev', 'holdout', 'test'):
        v = int(np.load(os.path.join(d8, 'engine8_%s.npz' % sp))['visits'])
        print('visits %-8s %d' % (sp, v))
        if v != 8:
            bad.append('visits:' + sp)
    print('A13.1 FAIL ' + ' '.join(bad) if bad else 'A13.1 PASS')
    return 1 if bad else 0



def check(ok, msg):
    print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
    if not ok:
        fails.append(msg)


if args.smd:
    sys.exit(smd_check())
means = {}
for sp in args.splits.split(','):
    path = os.path.join(args.dir, 'engine8_%s.npz' % sp)
    if not os.path.exists(path):
        check(False, '%s: file missing %s' % (sp, path))
        continue
    z = np.load(path)
    f = z['feat']
    ef.DATA = os.path.join(ROOT, 'data')
    source, g = ef.load_jobs(sp, calib=os.path.join(ROOT, 'data/humansl/calib_pool.csv'))
    check(len(z['gid']) == len(g) and (z['gid'] == g['gid'].to_numpy()).all(), '%s coverage: %d gids, exactly the split in order' % (sp, len(g)))
    check(f.dtype == np.float32 and f.shape == (len(z['gid']), 20) and list(z['feat_names']) == ef.FEAT_NAMES, '%s schema' % sp)
    check(bool(np.isfinite(f).all()), '%s all features finite' % sp)
    check(f[:, 9].min() >= 20 and f[:, 19].min() >= 20, '%s n_scored >= 20 (min own %d, opp %d)' % (sp, f[:, 9].min(), f[:, 19].min()))
    check(int(z['visits']) == 8 and not bool(z['shrunk']), '%s visits == 8, not shrunk' % sp)
    # gate signs from the raw arrays
    t, sc = z['turns'], z['score']
    db, dw = [], []
    store = ef.GameStore(source, ef.DATA)
    for i in range(0, len(t), 7):                                  # every 7th game is plenty for a sign check
        pos = {int(a): j for j, a in enumerate(t[i]) if a >= 0}
        mv = np.asarray(store.moves[int(g['start'][i]):int(g['start'][i]) + int(g['n_moves'][i])])
        for a, j in pos.items():
            if a + 1 in pos and a < len(mv) and mv[a] != 361:
                (db if a % 2 == 0 else dw).append(sc[i][pos[a + 1]] - sc[i][j])
    check(np.mean(db) < 0 < np.mean(dw), '%s signs: black-move change %.2f, white-move change %.2f' % (sp, np.mean(db), np.mean(dw)))
    check(f[:, 0].mean() > 0 and f[:, 10].mean() > 0 and f[:, 8].mean() > 0.15,
          '%s mean loss own %.3f opp %.3f, own top-1 %.3f' % (sp, f[:, 0].mean(), f[:, 10].mean(), f[:, 8].mean()))
    means[sp] = (f[:, 0].mean(), f[:, 10].mean())
    # moves file (rank-018 _moves schema): row, move, own, ploss, wrloss, logp, top1
    mp = os.path.join(args.dir, 'engine8_%s_moves.npz' % sp)
    if not os.path.exists(mp):
        check(False, '%s moves file missing' % sp)
    else:
        m = np.load(mp)
        cols = ['row', 'move', 'own', 'ploss', 'wrloss', 'logp', 'top1']
        check(all(c in m.files for c in cols) and (m['gid'] == z['gid']).all(), '%s moves schema (gid + %s)' % (sp, cols))
        ok_rng = m['row'].min() >= 0 and m['row'].max() < len(z['gid']) and set(np.unique(m['own'])) <= {0, 1}
        check(bool(ok_rng and np.isfinite(m['ploss']).all() and np.isfinite(m['wrloss']).all() and np.isfinite(m['logp']).all()),
              '%s moves: row range, own in {0,1}, finite ploss/wrloss/logp (%d rows)' % (sp, len(m['row'])))
        # consistency with feat: per-game own mean of clipped ploss == feat own_loss_mean; counts == n_scored
        own = m['own'] == 1
        cnt = np.bincount(m['row'][own], minlength=len(z['gid']))
        sm = np.bincount(m['row'][own], weights=np.clip(m['ploss'][own], 0, None), minlength=len(z['gid']))
        check(bool((cnt == f[:, 9]).all() and np.allclose(sm / np.maximum(cnt, 1), f[:, 0], atol=1e-3)),
              '%s moves file consistent with feat (own counts and clipped mean loss)' % sp)
    p1 = os.path.join(ROOT, 'data/engine/engine_%s.npz' % sp)
    if os.path.exists(p1):
        y = np.load(p1)['feat']
        print('  info %s: 8-visit vs 1-visit own loss_mean corr %.3f, means %.3f vs %.3f' % (sp, np.corrcoef(f[:, 0], y[:, 0])[0, 1], f[:, 0].mean(), y[:, 0].mean()))
    if sp == 'calib':
        pf = sorted(glob.glob(os.path.join(args.pilot, 'v8_chunk*.npz')))
        if pf:
            pg = np.concatenate([np.load(x)['gid'] for x in pf])
            pfe = np.concatenate([np.load(x)['feat'] for x in pf])
            pos = {int(a): i for i, a in enumerate(z['gid'])}
            ix = [pos[int(a)] for a in pg]
            for k, nm in ((0, 'loss_mean'), (1, 'loss_median'), (3, 'frac_gt3')):
                r = np.corrcoef(f[ix, k], pfe[:, k])[0, 1]
                if k == 0:
                    check(r >= 0.95, 'pilot (300 games) own_%s Kaggle-8 vs PC-8 corr %.4f >= 0.95' % (nm, r))
                else:
                    print('  info pilot own_%s Kaggle-8 vs PC-8 corr %.4f' % (nm, r))
        else:
            print('  (pilot files not found; skipped)')
if len(means) >= 2:
    for j, nm in ((0, 'own'), (1, 'opp')):
        v = np.array([m[j] for m in means.values()])
        check(np.abs(v / v.mean() - 1).max() < 0.06, 'cross-split %s mean loss within 6%%: %s' % (nm, {k: round(float(m[j]), 3) for k, m in means.items()}))
print('RESULT', 'FAIL' if fails else 'PASS', len(fails), 'failures')
sys.exit(1 if fails else 0)
