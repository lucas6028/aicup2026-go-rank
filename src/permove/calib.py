"""rank-015 permove: fit the question-level calibrator on the calibration players (train_v2, held out of training),
write the contract npz files, and score dev with evalkit.

    python -X utf8 src/permove/calib.py --feat-dir DIR --out-dir data/preds/permove [--sets dev,holdout,test]
                                         [--score-dev 1] [--curve 1] [--tag NAME]

Per game g: S_g[10] = summed log P(played | level) (generative), R_g[10] = summed rank-head log-softmax
(discriminative), N_g = number of scored own moves. A question sums its games (evalkit agg='sumlogp').
Calibrators, fitted by minimising the mean question CE over test-like draws of the calibration players
(evalkit.draws_for_players, R draws, 40 per level, num_games from the test distribution, <= 30 games/player):
    gen : z = a * S + b * N            disc: z = c * R + b * N            both: z = a * S + c * R + b * N
a, c > 0 (inverse temperatures), b[10] a per-move level bias (centred) that absorbs entropy differences between
the heads and the prior. Per-game logp = log_softmax(a*S_g + c*R_g + b*N_g): per-game normalisation subtracts a
per-game constant, so the question sum is unchanged up to a constant. Use agg='sumlogp' with these files.
`logp` = the "both" calibrator (pre-registered as the primary output); `logp_gen`, `logp_disc` are kept too.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SRC)
from data import K, LEVELS, calib_core, load_train_table, paths  # noqa: E402

VARIANTS = ('gen', 'disc', 'both')


def game_parts(feat):
    S = feat[:, 0:10] + feat[:, 10:20] + feat[:, 20:30]
    R = feat[:, 30:40]
    N = feat[:, 50:53].sum(1)
    return S.astype(np.float64), R.astype(np.float64), N.astype(np.float64)


def question_sums(gid, X, draws):
    """X [Ngames, d] per-game rows -> [R, Q, d] question sums (evalkit draw format)."""
    order = np.argsort(gid)
    pos = np.searchsorted(gid[order], draws['gids'])
    assert (gid[order][np.minimum(pos, len(gid) - 1)] == draws['gids']).all(), 'draw gid missing from features'
    rows = X[order[pos]]
    R, Q = draws['n'].shape
    out = np.empty((R, Q, X.shape[1]))
    for r in range(R):
        g0, g1 = draws['goff'][r], draws['goff'][r + 1]
        starts = np.concatenate([[0], np.cumsum(draws['n'][r])[:-1]])
        out[r] = np.add.reduceat(rows[g0:g1], starts, axis=0)
    return out


def logits(params, S, R, N, variant):
    la, lc, b = params['la'], params['lc'], params['b']
    b = b - b.mean()
    z = b * N[..., None]
    if variant in ('gen', 'both'):
        z = z + torch.exp(la) * S
    if variant in ('disc', 'both'):
        z = z + torch.exp(lc) * R
    return z


def fit(S, R, N, y, variant, iters=300):
    """S, R [M,10], N [M], y [M] (torch float64). Returns dict of floats/lists."""
    p = {'la': torch.tensor(np.log(0.02), dtype=torch.float64, requires_grad=True),
         'lc': torch.tensor(np.log(0.02), dtype=torch.float64, requires_grad=True),
         'b': torch.zeros(K, dtype=torch.float64, requires_grad=True)}
    opt = torch.optim.LBFGS(list(p.values()), lr=0.5, max_iter=iters, line_search_fn='strong_wolfe',
                            tolerance_grad=1e-10, tolerance_change=1e-12)

    def closure():
        opt.zero_grad()
        z = logits(p, S, R, N, variant)
        loss = torch.nn.functional.cross_entropy(z, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        loss = float(torch.nn.functional.cross_entropy(logits(p, S, R, N, variant), y))
    return {'a': float(torch.exp(p['la'])) if variant != 'disc' else 0.0,
            'c': float(torch.exp(p['lc'])) if variant != 'gen' else 0.0,
            'b': (p['b'] - p['b'].mean()).detach().numpy().tolist(), 'ce': loss}


def apply(cal, S, R, N):
    z = cal['a'] * S + cal['c'] * R + np.asarray(cal['b'])[None, :] * N[:, None]
    z = z - z.max(1, keepdims=True)
    return (z - np.log(np.exp(z).sum(1, keepdims=True))).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.dirname(SRC))
    ap.add_argument('--feat-dir', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--sets', default='dev')
    ap.add_argument('--R', type=int, default=100)
    ap.add_argument('--score-dev', type=int, default=1)
    ap.add_argument('--curve', type=int, default=0)
    ap.add_argument('--tag', default='permove')
    ap.add_argument('--apply-json', default=None, help='apply this calibration json; fit nothing (A5)')
    ap.add_argument('--score-variants', default='gen,disc,both')
    a = ap.parse_args()
    import evalkit as ek
    P = paths(a.root)
    if a.apply_json:
        cals = json.load(open(a.apply_json))
        print('applying calibrator', a.apply_json, {v: (round(cals[v]['a'], 5), round(cals[v]['c'], 6)) for v in VARIANTS},
              flush=True)
        return write_sets(a, ek, cals)
    cp = pd.read_csv(os.path.join(P['trial'], 'calib_players.csv'), dtype={'player_id': str})
    z = np.load(os.path.join(a.feat_dir, 'feat_calib.npz'))
    gid, feat = z['gid'], z['feat']
    ek.assert_no_leak(gid, 'dev')
    ek.assert_no_leak(gid, 'holdout')
    gt = load_train_table(P['data'])                 # has hd (train_hd.csv)
    core = calib_core(gt, P['trial'])                 # <= 30 question-colour games per calibration player
    have = set(gid.tolist())
    gbp = {}
    for p in cp.player_id:
        gg = core[p]
        assert len(gg) >= 5 and all(x in have for x in gg), (p, len(gg))
        gbp[p] = gg
    lev = {p: LEVELS.index(lv) for p, lv in zip(cp.player_id, cp.level)}
    print('calibration pool: %d players, games per player min %d / median %d (HD<=1, <= 30)' % (
        len(gbp), min(len(v) for v in gbp.values()), int(np.median([len(v) for v in gbp.values()]))), flush=True)
    draws = ek.draws_for_players(lev, gbp, R=a.R, seed=0)
    S, R, N = game_parts(feat)
    X = np.concatenate([S, R, N[:, None]], 1)
    Xq = question_sums(gid, X, draws)
    M = Xq.shape[0] * Xq.shape[1]
    Xq = torch.tensor(Xq.reshape(M, -1))
    y = torch.tensor(draws['label'].reshape(M), dtype=torch.long)
    cals = {}
    report = {}
    for v in VARIANTS:
        cals[v] = fit(Xq[:, :10], Xq[:, 10:20], Xq[:, 20], y, v)
        zq = logits({'la': torch.tensor(np.log(max(cals[v]['a'], 1e-300))), 'lc': torch.tensor(np.log(max(cals[v]['c'], 1e-300))),
                     'b': torch.tensor(cals[v]['b'])}, Xq[:, :10], Xq[:, 10:20], Xq[:, 20], v).numpy()
        zq = zq.reshape(draws['n'].shape + (K,))
        zq = zq - np.logaddexp.reduce(zq, axis=2, keepdims=True)
        res = ek.evaluate_questions(zq, 'dev', draws, boot=100)  # split tag only (no guard needed): calib players
        report[v] = res
        print('calib fit %-4s a=%.4g c=%.4g ce=%.4f | in-sample calib questions: %s' % (
            v, cals[v]['a'], cals[v]['c'], cals[v]['ce'],
            ' '.join('%s %.4f' % (k, res[k]['mean']) for k in ('balanced', 'expscore', 'argmax'))), flush=True)
    os.makedirs(a.out_dir, exist_ok=True)
    json.dump(cals, open(os.path.join(a.out_dir, '%s_calibration.json' % a.tag), 'w'), indent=1)
    write_sets(a, ek, cals)


def write_sets(a, ek, cals):
    os.makedirs(a.out_dir, exist_ok=True)
    for s in [x for x in a.sets.split(',') if x]:
        fz = np.load(os.path.join(a.feat_dir, 'feat_%s.npz' % s))
        Sg, Rg, Ng = game_parts(fz['feat'])
        if s == 'calib':                              # train_v2 players only, never dev/holdout
            ek.assert_no_leak(fz['gid'], 'dev')
            ek.assert_no_leak(fz['gid'], 'holdout')
        outs = {v: apply(cals[v], Sg, Rg, Ng) for v in VARIANTS}
        path = os.path.join(a.out_dir, '%s_%s.npz' % (a.tag, s))
        np.savez_compressed(path, gid=fz['gid'].astype(np.int64), logp=outs['both'], logp_gen=outs['gen'],
                            logp_disc=outs['disc'], feat=fz['feat'], feat_names=fz['feat_names'],
                            n_moves=fz['n_scored'], calibration=np.array(json.dumps(cals)))
        print('wrote', path, len(fz['gid']), 'games', flush=True)
        if s == 'dev' and a.score_dev:
            d = ek.make_draws('dev')
            for v in [x for x in a.score_variants.split(',') if x]:
                res = ek.evaluate_games({'gid': fz['gid'], 'logp': outs[v]}, 'dev', d, agg='sumlogp')
                print(ek.format_result(res, '[%s %s, agg=sumlogp]' % (a.tag, v)), flush=True)
            if a.curve:
                for v in VARIANTS:
                    cur = ek.curve({'gid': fz['gid'], 'logp': outs[v]}, 'dev', agg='sumlogp')
                    print('curve %s %s (balanced / expscore): ' % (a.tag, v) + '  '.join(
                        'n=%d %.4f/%.4f' % (k, r['balanced']['mean'], r['expscore']['mean']) for k, r in cur.items()),
                        flush=True)


if __name__ == '__main__':
    main()
