"""EDA over AI CUP 2026 Go data: training v1.1 (1M games, HD tags) + rank test set.
Reads raw CSVs only. Writes eda_stats.json next to this script.
Usage: python -I -X utf8 eda.py <train_dir> <tests_dir> <out_json>
"""
import sys, re, json, hashlib, time
import numpy as np
import pandas as pd
from multiprocessing import Pool

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
HDR = re.compile(r'^\(;SZ\[19\](?:HD\[(\d+)\])?')
FEATS = ['n_moves', 'own_line1', 'own_line2', 'own_line_mean', 'own_dist', 'own_far',
         'opp_line1', 'opp_dist', 'last_mover', 'early33']
NCOL = 16  # per-game numeric columns, see COLS
COLS = ['ok', 'hd', 'black', 'n_moves', 'own_line1', 'own_line2', 'own_line_mean', 'own_dist', 'own_far',
        'opp_line1', 'opp_dist', 'last_mover', 'first_kind', 'early33', 'h_lo', 'h_hi']


def game_feats(sgf, is_black, acc_phase, acc_board):
    """Return a list of NCOL numbers; ok=0 if the SGF is not the strict official format."""
    bad = [0] * NCOL
    m = HDR.match(sgf)
    if m is None or not sgf.endswith(')'):
        return bad
    hd = int(m.group(1)) if m.group(1) is not None else -1
    body = sgf[m.end():-1]
    if len(body) % 6 or len(body) == 0:
        return bad
    raw = body.encode('ascii')
    b = np.frombuffer(raw, np.uint8).reshape(-1, 6)
    if not ((b[:, 0] == 59).all() and (b[:, 2] == 91).all() and (b[:, 5] == 93).all()):
        return bad
    if not ((b[0::2, 1] == 66).all() and (b[1::2, 1] == 87).all()):
        return bad
    x = b[:, 3].astype(np.int16) - 97
    y = b[:, 4].astype(np.int16) - 97
    if x.min() < 0 or x.max() > 18 or y.min() < 0 or y.max() > 18:
        return bad
    n = x.shape[0]
    line = np.minimum(np.minimum(x, 18 - x), np.minimum(y, 18 - y))
    d = np.maximum(np.abs(np.diff(x)), np.abs(np.diff(y)))  # d[i-1]: move i vs move i-1
    o = 0 if is_black else 1
    own_line = line[o::2]
    opp_line = line[1 - o::2]
    own_d = d[1::2] if o == 0 else d[0::2]
    opp_d = d[0::2] if o == 0 else d[1::2]
    fx = min(int(x[o]), 18 - int(x[o]))
    fy = min(int(y[o]), 18 - int(y[o]))
    a, c = (fx, fy) if fx <= fy else (fy, fx)
    kind = 0 if (a, c) == (3, 3) else 1 if (a, c) == (2, 3) else 2 if (a, c) == (2, 2) else 3
    ex = x[o:40:2]
    ey = y[o:40:2]
    early33 = bool((((ex == 2) | (ex == 16)) & ((ey == 2) | (ey == 16))).any())
    idx = np.arange(o, n, 2)
    phase = (idx >= 50).astype(np.int64) + (idx >= 150)
    acc_phase += np.bincount(phase * 10 + np.minimum(own_line, 9), minlength=30)
    k = (50 - o + 1) // 2
    acc_board += np.bincount((y[o::2][:k].astype(np.int64)) * 19 + x[o::2][:k], minlength=361)
    h = hashlib.blake2b(raw, digest_size=8).digest()
    return [1, hd, int(is_black), n,
            float((own_line == 0).mean()), float((own_line == 1).mean()), float(own_line.mean()) + 1.0,
            float(own_d.mean()), float((own_d >= 5).mean()),
            float((opp_line == 0).mean()), float(opp_d.mean()),
            int((n - 1) % 2 == o), kind, int(early33),
            int.from_bytes(h[:4], 'little'), int.from_bytes(h[4:], 'little')]


def parse_train(args):
    path, li = args
    df = pd.read_csv(path)
    assert list(df.columns) == ['player_id', 'game_id', 'rank', 'color', 'sgf_content'], df.columns
    N = len(df)
    out = np.zeros((N, NCOL), np.float64)
    acc_phase = np.zeros(30, np.int64)
    acc_board = np.zeros(361, np.int64)
    cols = df['color'].values
    sg = df['sgf_content'].values
    for i in range(N):
        out[i] = game_feats(sg[i], cols[i] == 'B', acc_phase, acc_board)
    meta = dict(rank_ok=bool((df['rank'] == LEVELS[li]).all()),
                colors=sorted(df['color'].unique().tolist()),
                game_id_unique=int(df['game_id'].nunique()))
    return li, df['player_id'].values, out, acc_phase, acc_board, meta


def q(a, ps):
    return [float(v) for v in np.percentile(a, ps)]


def main():
    train_dir, tests_dir, out_json = sys.argv[1:4]
    t0 = time.time()
    import os, pickle
    cached = os.path.exists(out_json + '.train.pkl')
    if cached:
        res = []
    else:
        with Pool(5) as pool:
            res = pool.map(parse_train, [(f'{train_dir}/train_{l}.csv', i) for i, l in enumerate(LEVELS)])
        res.sort(key=lambda r: r[0])
    print('parsed train', round(time.time() - t0, 1), 's', flush=True)

    frames, phase_lv, board_lv, metas = [], [], [], []
    for li, pid, out, ap, ab, meta in res:
        f = pd.DataFrame(out, columns=COLS)
        f['level'] = li
        f['player_id'] = pid
        frames.append(f)
        phase_lv.append(ap.reshape(3, 10))
        board_lv.append(ab)
        metas.append(meta)
    if cached:
        G, phase_lv, board_lv, metas = pickle.load(open(out_json + '.train.pkl', 'rb'))
    else:
        G = pd.concat(frames, ignore_index=True)
        pickle.dump((G, phase_lv, board_lv, metas), open(out_json + '.train.pkl', 'wb'), protocol=4)
    G['hash'] = G['h_lo'].astype(np.uint64) + (G['h_hi'].astype(np.uint64) << np.uint64(32))
    G['hd'] = G['hd'].astype(int)
    S = {}

    # ---------- test ----------
    tq = []
    for split in ['public', 'private']:
        d = pd.read_csv(f'{tests_dir}/rank_prediction_test_{split}.csv', dtype=str, keep_default_na=False)
        d['split'] = split
        tq.append(d)
    TQ = pd.concat(tq, ignore_index=True)
    TQ['num_games'] = TQ['num_games'].astype(int)
    rows, t_phase, t_board = [], np.zeros(30, np.int64), np.zeros(361, np.int64)
    filled_mismatch = 0
    for r in TQ.itertuples(index=False):
        rd = r._asdict()
        n_filled = sum(1 for k in range(1, 21) if rd[f'sgf_{k}'] != '')
        first_n_filled = all(rd[f'sgf_{k}'] != '' and rd[f'color_{k}'] != '' for k in range(1, r.num_games + 1))
        if n_filled != r.num_games or not first_n_filled:
            filled_mismatch += 1
        for k in range(1, r.num_games + 1):
            v = game_feats(rd[f'sgf_{k}'], rd[f'color_{k}'] == 'B', t_phase, t_board)
            rows.append([r.question_id, r.split, r.num_games, k] + v)
    T = pd.DataFrame(rows, columns=['question_id', 'split', 'num_games', 'k'] + COLS)
    T['hash'] = T['h_lo'].astype(np.uint64) + (T['h_hi'].astype(np.uint64) << np.uint64(32))
    T['hd'] = T['hd'].astype(int)
    print('parsed test', round(time.time() - t0, 1), 's', flush=True)

    # ---------- 1. format / overview ----------
    S['overview'] = dict(
        train_games=int(len(G)), train_ok=int(G.ok.sum()), train_players=int(G.player_id.nunique()),
        players_multi_level=int((G.groupby('player_id')['level'].nunique() > 1).sum()),
        rank_col_ok=all(m['rank_ok'] for m in metas),
        game_id_unique_per_file=[m['game_id_unique'] for m in metas],
        train_dup_games=int(len(G) - G.hash.nunique()),
        test_questions=int(len(TQ)), test_games=int(len(T)), test_ok=int(T.ok.sum()),
        test_filled_mismatch=int(filled_mismatch),
        test_dup_inside=int(len(T) - T.hash.nunique()),
        test_in_train=int(T.hash.isin(set(G.hash.values)).sum()),
        test_q_ids_unique=int(TQ.question_id.nunique()),
        train_moves_total=int(G.n_moves.sum()), test_moves_total=int(T.n_moves.sum()),
    )

    # ---------- 2. players ----------
    pg = G.groupby(['level', 'player_id']).agg(n=('ok', 'size'), nb=('black', 'sum')).reset_index()
    pg['nw'] = pg.n - pg.nb
    bins = [1, 5, 10, 20, 50, 100, 200, 500, 1000, 10**9]
    blabels = ['1–4', '5–9', '10–19', '20–49', '50–99', '100–199', '200–499', '500–999', '1000+']
    per_level = []
    for li, l in enumerate(LEVELS):
        p = pg[pg.level == li]
        n = p.n.values.astype(float)
        srt = np.sort(n)[::-1]
        top10 = srt[:max(1, int(round(len(srt) * 0.1)))].sum() / n.sum()
        hist_p = np.histogram(n, bins)[0]
        hist_g = np.histogram(n, bins, weights=n)[0]
        g = G[G.level == li]
        ws = (p.nw / p.n)[p.n >= 20]
        per_level.append(dict(
            level=l, players=int(len(p)), games=int(n.sum()),
            gpp=dict(min=int(n.min()), p25=float(np.percentile(n, 25)), median=float(np.median(n)),
                     mean=float(n.mean()), p75=float(np.percentile(n, 75)), p90=float(np.percentile(n, 90)), max=int(n.max())),
            eff_players=float(n.sum() ** 2 / (n ** 2).sum()), top10_share=float(top10),
            hist_players=hist_p.tolist(), hist_games=[float(v) for v in hist_g],
            q_eligible=int(((p.nb >= 5) | (p.nw >= 5)).sum()),
            q_eligible20=int(((p.nb >= 20) | (p.nw >= 20)).sum()),
            w_share=float(1 - g.black.mean()),
            colour_skewed=float(((ws < 0.3) | (ws > 0.7)).mean()),
            len_q=q(g.n_moves, [0, 10, 25, 50, 75, 90, 100]), len_mean=float(g.n_moves.mean()),
            hd=[float((g.hd == 0).mean()), float((g.hd == 1).mean()), float((g.hd == 2).mean()),
                float((g.hd == 3).mean()), float((g.hd >= 4).mean())],
            hd1_black=float(g[g.hd == 1].black.mean()), hd2p_black=float(g[g.hd >= 2].black.mean()),
        ))
    S['per_level'] = per_level
    S['gpp_bins'] = blabels
    n_all = pg.n.values.astype(float)
    srt = np.sort(n_all)
    S['players_all'] = dict(
        gpp=q(n_all, [0, 10, 25, 50, 75, 90, 99, 100]), mean=float(n_all.mean()),
        lorenz=[[float(i / 20), float(srt[:int(len(srt) * i / 20)].sum() / srt.sum())] for i in range(21)],
        top10_share=float(np.sort(n_all)[::-1][:int(round(len(n_all) * 0.1))].sum() / n_all.sum()),
        top1pct_share=float(np.sort(n_all)[::-1][:int(round(len(n_all) * 0.01))].sum() / n_all.sum()),
        lt5=int((n_all < 5).sum()), ge100=int((n_all >= 100).sum()), ge1000=int((n_all >= 1000).sum()),
        eff_players=float(n_all.sum() ** 2 / (n_all ** 2).sum()),
        hd_values=sorted(int(v) for v in G.hd.unique()),
        hd_counts={str(int(k)): int(v) for k, v in G.hd.value_counts().sort_index().items()},
    )

    # ---------- 3. length ----------
    lb = np.arange(100, 461, 20)
    S['length'] = dict(
        bins=lb[:-1].tolist(),
        train=[float(v) for v in np.histogram(G.n_moves, lb)[0] / len(G)],
        test=[float(v) for v in np.histogram(T.n_moves, lb)[0] / len(T)],
        by_level=[[float(v) for v in np.histogram(G[G.level == li].n_moves, lb)[0] / (G.level == li).sum()] for li in range(10)],
        train_q=q(G.n_moves, [0, 1, 10, 50, 90, 99, 100]), test_q=q(T.n_moves, [0, 1, 10, 50, 90, 99, 100]),
        train_mean=float(G.n_moves.mean()), test_mean=float(T.n_moves.mean()),
        train_gt_test_max=int((G.n_moves > T.n_moves.max()).sum()),
        even_share_train=float((G.n_moves % 2 == 0).mean()), even_share_test=float((T.n_moves % 2 == 0).mean()),
    )

    # ---------- 4. test structure ----------
    tqg = T.groupby('question_id').agg(split=('split', 'first'), n=('k', 'size'), black=('black', 'mean'),
                                       hd1=('hd', lambda s: float((s == 1).mean())), len_mean=('n_moves', 'mean'))
    test = {}
    for sp in ['public', 'private', 'all']:
        d = tqg if sp == 'all' else tqg[tqg.split == sp]
        tg = T if sp == 'all' else T[T.split == sp]
        ng = d.n.value_counts().sort_index()
        test[sp] = dict(
            questions=int(len(d)), games=int(len(tg)),
            num_games={str(int(k)): int(v) for k, v in ng.items()},
            q_black=int((d.black == 1).sum()), q_white=int((d.black == 0).sum()),
            q_mixed=int(((d.black > 0) & (d.black < 1)).sum()),
            w_share_games=float(1 - tg.black.mean()),
            hd={str(int(k)): int(v) for k, v in tg.hd.value_counts().sort_index().items()},
            hd1_share_games=float((tg.hd == 1).mean()),
            hd1_q_buckets=[int((d.hd1 == 0).sum()), int(((d.hd1 > 0) & (d.hd1 <= .25)).sum()),
                           int(((d.hd1 > .25) & (d.hd1 <= .5)).sum()), int(((d.hd1 > .5) & (d.hd1 <= .75)).sum()),
                           int((d.hd1 > .75).sum())],
            len_mean=float(tg.n_moves.mean()), len_median=float(tg.n_moves.median()),
            feat_means={f: float(tg[f].mean()) for f in FEATS},
            first_kind=[float((tg.first_kind == k).mean()) for k in range(4)],
            hd1_black=float(tg[tg.hd == 1].black.mean()),
        )
    # HD1 share by colour of the question and by num_games
    test['hd1_by_colour'] = dict(black=float(T[T.black == 1].hd.eq(1).mean()), white=float(T[T.black == 0].hd.eq(1).mean()))
    test['hd1_by_numgames'] = {str(int(k)): float(v) for k, v in T.groupby('num_games').hd.apply(lambda s: (s == 1).mean()).items()}
    S['test'] = test

    # train per-player HD1 share buckets among HD<=1 games, players with >=5 such games (for comparison with questions)
    G1 = G[G.hd <= 1]
    ph = G1.groupby(['level', 'player_id']).agg(n=('ok', 'size'), hd1=('hd', 'mean')).reset_index()
    ph = ph[ph.n >= 5]
    S['train_player_hd1'] = dict(
        buckets_by_level=[[float((d.hd1 == 0).mean()), float(((d.hd1 > 0) & (d.hd1 <= .25)).mean()),
                           float(((d.hd1 > .25) & (d.hd1 <= .5)).mean()), float(((d.hd1 > .5) & (d.hd1 <= .75)).mean()),
                           float((d.hd1 > .75).mean())] for _, d in ph.groupby('level')],
        mean_by_level=[float(d.hd1.mean()) for _, d in ph.groupby('level')],
        hd_ge1_share_by_level=[float((G[G.level == li].hd >= 1).mean()) for li in range(10)],
        hd1_share_among_le1_by_level=[float(G1[G1.level == li].hd.mean()) for li in range(10)],
        hd1_share_among_le1_all=float(G1.hd.mean()),
    )

    # ---------- 5. level signals (HD<=1 games, the kind of game the test set contains) ----------
    sig = {}
    lvl_means = G1.groupby('level')[FEATS].mean()
    sig['level_means'] = {f: [float(v) for v in lvl_means[f].values] for f in FEATS}
    sig['test_means'] = {f: float(T[f].mean()) for f in FEATS}
    sig['train_means'] = {f: float(G1[f].mean()) for f in FEATS}
    sig['train_sd'] = {f: float(G1[f].std()) for f in FEATS}
    sig['smd_test_vs_train'] = {f: float((T[f].mean() - G1[f].mean()) / G1[f].std()) for f in FEATS}
    sig['spearman_game'] = {f: float(G1[[f, 'level']].corr(method='spearman').iloc[0, 1]) for f in FEATS}
    pm = G1.groupby(['level', 'player_id'])[FEATS].mean().reset_index()
    pn = G1.groupby(['level', 'player_id']).size().reset_index(name='n')
    pm = pm.merge(pn, on=['level', 'player_id'])
    sig['spearman_player'] = {f: float(pm[[f, 'level']].corr(method='spearman').iloc[0, 1]) for f in FEATS}
    pm20 = pm[pm.n >= 20]
    sig['spearman_player20'] = {f: float(pm20[[f, 'level']].corr(method='spearman').iloc[0, 1]) for f in FEATS}
    sig['n_players'] = int(len(pm)); sig['n_players20'] = int(len(pm20)); sig['n_games'] = int(len(G1))
    # variance components: level / player within level / game within player
    vc = {}
    P10 = pm[pm.n >= 10]
    keep = G1.merge(P10[['player_id']], on='player_id')
    for f in FEATS:
        gp = keep.groupby('player_id')[f]
        var_i = gp.var(ddof=1)
        n_i = gp.size()
        Vg = float(((n_i - 1) * var_i).sum() / (n_i - 1).sum())
        mean_i = gp.mean()
        lev_i = keep.groupby('player_id')['level'].first()
        Vp_l, mu_l = [], []
        for li in range(10):
            mk = lev_i == li
            Vp_l.append(max(0.0, float(mean_i[mk].var(ddof=1) - (Vg / n_i[mk]).mean())))
            mu_l.append(float(mean_i[mk].mean()))
        Vp = float(np.mean(Vp_l))
        Vl = float(np.var(mu_l))
        tot = Vl + Vp + Vg
        vc[f] = dict(Vl=Vl, Vp=Vp, Vg=Vg, share=[Vl / tot, Vp / tot, Vg / tot],
                     eta2={str(n): Vl / (Vl + Vp + Vg / n) for n in [1, 5, 10, 20]},
                     eta2_inf=Vl / (Vl + Vp), level_means_playerweighted=mu_l)
    sig['variance'] = vc
    sig['variance_players'] = int(len(P10))
    # first own move kind by level + early 3-3
    sig['first_kind_by_level'] = [[float((d.first_kind == k).mean()) for k in range(4)] for _, d in G1.groupby('level')]
    sig['first_kind_by_level_black'] = [[float((d.first_kind == k).mean()) for k in range(4)] for _, d in G1[G1.black == 1].groupby('level')]
    sig['first_kind_test'] = [float((T.first_kind == k).mean()) for k in range(4)]
    sig['first_kind_train'] = [float((G1.first_kind == k).mean()) for k in range(4)]
    S['signals'] = sig

    # line share by phase and level; board heat (own moves among the first 50 moves)
    S['phase_line'] = dict(
        by_level=[(p / p.sum(axis=1, keepdims=True)).tolist() for p in phase_lv],
        test=(t_phase.reshape(3, 10) / t_phase.reshape(3, 10).sum(axis=1, keepdims=True)).tolist())
    S['board'] = dict(by_level=[(b / b.sum()).tolist() for b in board_lv], test=(t_board / t_board.sum()).tolist())

    # public vs private two-sample checks (question level means)
    tf = T.groupby('question_id').agg(split=('split', 'first'), **{f: (f, 'mean') for f in FEATS},
                                      hd1=('hd', lambda s: float((s == 1).mean())), n=('k', 'size'), black=('black', 'mean'))
    pp = {}
    for f in FEATS + ['hd1', 'n', 'black']:
        a = tf[tf.split == 'public'][f].values
        b = tf[tf.split == 'private'][f].values
        se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        pp[f] = dict(public=float(a.mean()), private=float(b.mean()), z=float((a.mean() - b.mean()) / se))
    S['pub_vs_priv'] = pp

    with open(out_json, 'w', encoding='utf-8') as fh:
        json.dump(S, fh)
    print('done', round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    main()
