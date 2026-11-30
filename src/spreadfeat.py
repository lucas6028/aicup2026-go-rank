"""A8 source `spread` (rank-017): question-level robust / tail statistics from per-move arrays that already exist.

Per question (pooled over its games), 26 features:
  humanSL own moves (data/humansl/humansl_<split>.npz, logp_move [N,20,6], first n_scored moves of each game):
    hsl_med_<p>   median logP per profile (6)
    hsl_best_<p>  share of moves where profile p has the highest logP of the 6 (6)
    hsl_low_<p>   share of moves with logP < ln(0.01) (6)
  engine moves table (data/engine/engine_<split>_moves.npz: row -> gid, own flag, ploss signed):
    point loss clipped at 0 per move (rank-018's definition of its loss features)
    eng_own_p75, eng_own_p90, eng_opp_p75, eng_opp_p90   pooled percentiles (4)
    eng_own_gsd, eng_opp_gsd   SD (ddof 0) over the question's games of each game's mean point loss; 0 when n = 1 (2)
  cnn_v2 (data/preds/cnn_v2/cnn_v2_<split>.npz): per-game expected level sum_c c * softmax(logp)
    cnn_e_min, cnn_e_max (2)

    python -X utf8 src/spreadfeat.py selftest       # synthetic question with hand-computed answers
    python -X utf8 src/spreadfeat.py contract       # coverage + finiteness on dev / calib / test (holdout: files only)
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 10
LN001 = np.log(0.01)
FILES = {   # inputs per split (the frozen stacker model records their SHA-256 as the members of source `spread`)
    'humansl': 'data/humansl/humansl_{split}.npz',
    'engine_moves': 'data/engine/engine_{split}_moves.npz',
    'cnn': 'data/preds/cnn_v2/cnn_v2_{split}.npz',
}
PROFILES = ['15k', '8k', '2k', '2d', '4d', '6d']
NAMES = (['hsl_med_' + p for p in PROFILES] + ['hsl_best_' + p for p in PROFILES] + ['hsl_low_' + p for p in PROFILES]
         + ['eng_own_p75', 'eng_own_p90', 'eng_opp_p75', 'eng_opp_p90', 'eng_own_gsd', 'eng_opp_gsd',
            'cnn_e_min', 'cnn_e_max'])


def _lookup(sg, need, what):
    pos = np.searchsorted(sg, need)
    pos[pos >= len(sg)] = 0
    bad = sg[pos] != need
    if bad.any():
        raise KeyError('spread/%s: %d needed gids missing (e.g. %s)' % (what, len(np.unique(need[bad])),
                                                                       np.unique(need[bad])[:5]))
    return pos


class Tables:
    """Per-split per-game arrays, indexed by sorted gid."""

    def __init__(self, split, files=None):
        f = {k: os.path.join(ROOT, v.format(split=split)) for k, v in (files or FILES).items()}
        h = np.load(f['humansl'])
        o = np.argsort(h['gid'])
        self.h_gid = h['gid'][o].astype(np.int64)
        self.h_lm = h['logp_move'][o].astype(np.float64)                       # [N,20,6]
        fn = [str(x) for x in h['feat_names']]
        self.h_ns = h['feat'][o, fn.index('n_scored')].astype(int)
        assert list(h['profiles']) == ['rank_' + p for p in PROFILES]
        valid = np.arange(self.h_lm.shape[1])[None, :] < self.h_ns[:, None]
        if not np.isfinite(self.h_lm[valid]).all():
            raise ValueError('humanSL %s: non-finite logP on scored moves' % split)
        e = np.load(f['engine_moves'])
        g = e['gid'].astype(np.int64)[e['row']]
        own = e['own'].astype(bool)
        pl = np.maximum(e['ploss'].astype(np.float64), 0.0)
        if not np.isfinite(pl).all():
            raise ValueError('engine moves %s: non-finite point loss' % split)
        order = np.lexsort((~own, g))                                          # by gid, own first
        g, own, pl = g[order], own[order], pl[order]
        self.e_gid = np.unique(e['gid'].astype(np.int64))
        key = np.searchsorted(self.e_gid, g) * 2 + (~own).astype(int)          # 2*game + (0 own / 1 opp)
        cnt = np.bincount(key, minlength=2 * len(self.e_gid))
        self.e_off = np.concatenate([[0], np.cumsum(cnt)])
        self.e_pl = pl
        s = np.bincount(key, weights=pl, minlength=2 * len(self.e_gid))
        self.e_mean = np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan).reshape(-1, 2)   # per game: own, opp
        c = np.load(f['cnn'])
        o = np.argsort(c['gid'])
        lp = c['logp'][o].astype(np.float64)
        p = np.exp(lp - lp.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        self.c_gid = c['gid'][o].astype(np.int64)
        self.c_e = p @ np.arange(K, dtype=float)


def question_stats(lm_list, own_list, opp_list, own_means, opp_means, e_list):
    """26 features of one question from its games' arrays (pure; used by the self-test)."""
    m = np.concatenate(lm_list, axis=0)                                        # [moves, 6]
    best = np.bincount(m.argmax(1), minlength=6) / len(m)
    own, opp = np.concatenate(own_list), np.concatenate(opp_list)
    if len(own) == 0 or len(opp) == 0:
        raise ValueError('spread: question with no scored engine move on one side')
    return np.concatenate([np.median(m, 0), best, (m < LN001).mean(0),
                           np.percentile(own, [75, 90]), np.percentile(opp, [75, 90]),
                           [np.std(own_means), np.std(opp_means)], [np.min(e_list), np.max(e_list)]])


def question_features(split, gids, n, tables=None):
    """[Q, 26] spread features for questions given as flat gids + games per question."""
    t = tables or Tables(split)
    gids = np.asarray(gids, np.int64)
    n = np.asarray(n, np.int64)
    hp = _lookup(t.h_gid, gids, 'humansl ' + split)
    ep = _lookup(t.e_gid, gids, 'engine moves ' + split)
    cp = _lookup(t.c_gid, gids, 'cnn ' + split)
    out = np.empty((len(n), len(NAMES)))
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    for q, (a, k) in enumerate(zip(starts, n)):
        hi, ei, ci = hp[a:a + k], ep[a:a + k], cp[a:a + k]
        out[q] = question_stats([t.h_lm[i, :t.h_ns[i]] for i in hi],
                                [t.e_pl[t.e_off[2 * i]:t.e_off[2 * i + 1]] for i in ei],
                                [t.e_pl[t.e_off[2 * i + 1]:t.e_off[2 * i + 2]] for i in ei],
                                t.e_mean[ei, 0], t.e_mean[ei, 1], t.c_e[ci])
    if not np.isfinite(out).all():
        raise ValueError('spread %s: non-finite features in %d questions' % (split, int((~np.isfinite(out).all(1)).sum())))
    return out, list(NAMES)


def selftest():
    """Two synthetic games with hand-computed answers."""
    g1 = np.array([[-1.0, -2.0, -3.0, -4.0, -5.0, -6.0],      # best: profile 0
                   [-6.0, -5.0, -4.0, -3.0, -2.0, -1.0]])     # best: profile 5
    g2 = np.array([[-3.0, -1.0, -9.0, -9.0, -9.0, -9.0]])     # best: profile 1; -9 < ln .01 = -4.605
    own1, own2 = np.array([0.0, 2.0, 4.0]), np.array([10.0])
    opp1, opp2 = np.array([1.0]), np.array([3.0, 5.0])
    x = question_stats([g1, g2], [own1, own2], [opp1, opp2], np.array([2.0, 10.0]), np.array([1.0, 4.0]),
                       np.array([3.2, 5.7]))
    d = dict(zip(NAMES, x))
    exp = {'hsl_med_15k': -3.0, 'hsl_med_8k': -2.0, 'hsl_med_6d': -6.0,
           'hsl_best_15k': 1 / 3, 'hsl_best_8k': 1 / 3, 'hsl_best_6d': 1 / 3, 'hsl_best_2k': 0.0,
           # ln .01 = -4.605: 15k {-1,-6,-3} 1/3, 8k {-2,-5,-1} 1/3, 2k {-3,-4,-9} 1/3, 4d {-5,-2,-9} 2/3, 6d {-6,-1,-9} 2/3
           'hsl_low_15k': 1 / 3, 'hsl_low_8k': 1 / 3, 'hsl_low_2k': 1 / 3, 'hsl_low_4d': 2 / 3, 'hsl_low_6d': 2 / 3,
           'eng_own_p75': 5.5, 'eng_own_p90': 8.2,   # sorted 0,2,4,10: p75 = 4 + .25*6, p90 = 4 + .7*6
           'eng_opp_p75': 4.0, 'eng_opp_p90': 4.6,   # 1,3,5: p75 = 3 + .5*2, p90 = 3 + .8*2
           'eng_own_gsd': 4.0, 'eng_opp_gsd': 1.5, 'cnn_e_min': 3.2, 'cnn_e_max': 5.7}
    bad = {k: (d[k], v) for k, v in exp.items() if abs(d[k] - v) > 1e-12}
    assert not bad, bad
    x1 = question_stats([g1], [own1], [opp1], np.array([2.0]), np.array([1.0]), np.array([3.2]))
    assert dict(zip(NAMES, x1))['eng_own_gsd'] == 0.0 and dict(zip(NAMES, x1))['cnn_e_min'] == 3.2
    print('spreadfeat selftest: %d hand-computed values match (incl. n = 1 -> SD 0); 26 names' % len(exp))
    return True


def contract():
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import evalkit as ek
    import pandas as pd
    import stacker as stk
    pl = ek.pools()
    need = {'dev': np.unique([int(x) for c in pl.loc[pl.split == 'dev', 'core'].dropna() for x in c.split(';')]),
            'holdout': np.unique([int(x) for c in pl.loc[pl.split == 'holdout', 'core'].dropna() for x in c.split(';')]),
            'calib': np.unique(pd.read_csv(stk.CALIB_POOL).gid.to_numpy(np.int64)),
            'test': np.unique(pd.read_csv(os.path.join(stk.DATA, 'test_games.csv')).gid.to_numpy(np.int64))}
    for sp in ('dev', 'calib', 'test', 'holdout'):
        t = Tables(sp)
        for nm, sg in (('humansl', t.h_gid), ('engine moves', t.e_gid), ('cnn', t.c_gid)):
            _lookup(sg, need[sp], '%s %s' % (nm, sp))
        miss = np.isnan(t.e_mean[np.searchsorted(t.e_gid, need[sp])]).any(1).sum()
        print('%s: all %d pool gids present in humansl / engine moves / cnn; games without own or opp scored moves: %d'
              % (sp, len(need[sp]), miss))
        # engine per-game mean of clipped loss == rank-018's own_loss_mean / opp_loss_mean
        ef = np.load(os.path.join(ROOT, 'data/engine/engine_%s.npz' % sp))
        fn = [str(x) for x in ef['feat_names']]
        o = np.argsort(ef['gid'])
        ref = ef['feat'][o][:, [fn.index('own_loss_mean'), fn.index('opp_loss_mean')]]
        err = np.nanmax(np.abs(t.e_mean[np.searchsorted(t.e_gid, ef['gid'][o])] - ref))
        print('   per-game mean clipped point loss vs rank-018 own/opp_loss_mean: max abs diff %.2e' % err)
        if sp == 'holdout':
            continue                               # holdout: files prepared and coverage checked; not featurised here
        if sp == 'test':
            qi, g, n = stk.test_questions()
        else:
            d = ek.make_draws('dev') if sp == 'dev' else stk.calib_draws()
            g, n = d['gids'], d['n'].ravel()
        x, _ = question_features(sp, g, n, t)
        print('   %s features %s finite %s; mean of medians %s' % (sp, x.shape, np.isfinite(x).all(),
                                                                 np.round(x[:, :6].mean(0), 3)))
    print('spreadfeat contract: PASS')


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'selftest'
    selftest() if cmd == 'selftest' else contract()
