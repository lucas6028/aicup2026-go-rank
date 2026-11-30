"""rank-024 b1: an unbiased benchmark for direction-B matchers (identity only; no rank label is read).

Direction B has to find the sides played by a question's player among the anonymous opponent sides of gallery
games, knowing only the 5-20 games of the question. Those sides are anonymous, so there is no truth for them.
But the task has the same shape as: "which other games did this calib player play?", and for a calib player's OWN
games the truth is known.

  questions  : calib draws 0..R-1 (400 calib players each; nobody in the validation gallery, never an encoder class)
  positives  : own games of the same calib player outside the 30-game pool the questions are drawn from
               (up to 20 of the question colour, up to 20 of the other colour; seeded)
  distractors: 30,000 random anonymous opponent sides of gallery games (what pool B is made of)

Stages:
    b1_bbench.py sets          side lists -> data/oppid/bbench/sets.npz
    b1_bbench.py emb           run1 embeddings of the positive sides (GPU, small) -> bbench/emb_pos.npy
    b1_bbench.py scores        dense scores [sides, R, 400] of each matcher -> bbench/score_{enc,nb}.npy
    b1_bbench.py report [k=v]  recall at fixed false-match rates, alone and combined
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'src')
sys.path.insert(0, SRC)
import oppid  # noqa: E402
import stacker  # noqa: E402

OUT = os.path.join(oppid.DATA, 'oppid', 'bbench')
os.makedirs(OUT, exist_ok=True)
RUN = os.path.join(oppid.DATA, 'sid', os.environ.get('BB_RUN', 'run1'))
TAG = '' if os.environ.get('BB_RUN', 'run1') == 'run1' else '_' + os.environ['BB_RUN']
R, NPOS, NDIS = 4, 20, 30000
K_OPEN, MU_NB = 12, 3.0
t0 = time.time()
say = lambda *a: print('[%5.0fs]' % (time.time() - t0), *a, flush=True)  # noqa: E731


def base():
    g, mv = oppid.load_train()
    part = g['player_id'].map(oppid.split_players()).to_numpy()
    return g, mv, part


def stage_sets():
    g, mv, part = base()
    rng = np.random.default_rng(24)
    cp = pd.read_csv(os.path.join(oppid.ROOT, 'logs', 'trials', 'rank-015-permove', 'calib_players.csv'), dtype={'player_id': str})
    pool = set(pd.read_csv(stacker.CALIB_POOL)['gid'].tolist())
    gc = g[(part == 'calib') & (g['hd'] <= 1)]
    by = {k: v.to_numpy() for k, v in gc.groupby(['player_id', 'color'])['gid']}
    pos, owner, same = [], [], []
    for pi, (p, c) in enumerate(zip(cp['player_id'], cp['colour'])):
        a = np.array([x for x in by.get((p, c), []) if x not in pool], np.int64)
        b = by.get((p, 'W' if c == 'B' else 'B'), np.zeros(0, np.int64))
        a, b = rng.permutation(a)[:NPOS], rng.permutation(b)[:NPOS]
        pos += list(a) + list(b)
        owner += [p] * (len(a) + len(b))
        same += [True] * len(a) + [False] * len(b)
    dis = np.sort(rng.choice(np.where(part == 'gallery')[0], NDIS, replace=False))
    np.savez(os.path.join(OUT, 'sets.npz'), pos=np.array(pos, np.int64), owner=np.array(owner), same=np.array(same), dis=dis)
    say('positives %d (same colour %d, other %d) of %d calib players; distractors %d' % (
        len(pos), sum(same), len(same) - sum(same), len(set(owner)), len(dis)))


def stage_emb():
    import torch
    sys.path.insert(0, os.path.join(SRC, 'cnn_v2'))
    sys.path.insert(0, os.path.join(SRC, 'sid'))
    import common as C
    from infer import load_model, embed
    g, mv, part = base()
    s = np.load(os.path.join(OUT, 'sets.npz'))
    rows = s['pos']
    assert (part[rows] == 'calib').all()
    dev = torch.device('cuda')
    model, ck = load_model(os.path.join(RUN, 'best.pth'), dev)
    tab = g.iloc[rows]
    out = np.lib.format.open_memmap(os.path.join(OUT, 'emb_pos%s.npy' % TAG), mode='w+', dtype=np.float16, shape=(len(rows), model.cfg['emb']))
    embed(model, C.Packed('train', oppid.DATA), tab['start'].to_numpy(np.int64), tab['n_moves'].to_numpy(np.int64),
          (tab['color'] == 'W').to_numpy().astype(np.int64), (tab['hd'] == 1).to_numpy().astype(np.int64), dev, out, np.arange(len(rows)), batch=256, log=say)
    say('embedded %d positive sides (their own side) with %s' % (len(rows), RUN))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def stage_scores():
    import torch
    g, mv, part = base()
    N = len(g)
    is_b = (g['color'] == 'B').to_numpy()
    s = np.load(os.path.join(OUT, 'sets.npz'))
    pos, dis = s['pos'], s['dis']
    d = stacker.calib_draws(R=200, seed=0)
    gids = d['gids'][:d['goff'][R]]
    n = d['n'][:R]
    Q = n.shape[1]
    assert (part[gids] == 'calib').all() and not np.isin(pos, gids).any(), 'a positive side is a question game'
    prof_of_game = np.repeat(np.arange(R * Q), n.ravel())
    qblack = is_b[gids[np.concatenate([[0], np.cumsum(n.ravel())[:-1]])]].reshape(R, Q)
    side_black = np.concatenate([is_b[pos], ~is_b[dis]])                 # positives: the owner's side; distractors: the opponent's
    nside = len(pos) + len(dis)
    # ---- encoder prototypes (centred, as s6)
    own = np.load(os.path.join(RUN, 'emb_train_own.npy'), mmap_mode='r')
    opp = np.load(os.path.join(RUN, 'emb_train_opp.npy'), mmap_mode='r')
    scale = torch.load(os.path.join(RUN, 'best.pth'), map_location='cpu', weights_only=False)['cfg']['scale']
    rs = np.random.default_rng(0).choice(np.where(part == 'gallery')[0], 50000, replace=False)
    MUc = np.asarray(opp[np.sort(rs)], np.float32).mean(0)
    cen = lambda x: unit(np.asarray(x, np.float32) - MUc[None, :])  # noqa: E731
    eq = np.asarray(own[np.sort(gids)], np.float32)[np.argsort(np.argsort(gids))]
    assert (np.abs(eq).sum(1) > 0).all(), 'a question game has no own-side embedding in this run'
    sums = np.zeros((R * Q, eq.shape[1]), np.float32)
    np.add.at(sums, prof_of_game, cen(eq))
    proto = unit(sums)
    ep = os.path.join(OUT, 'emb_pos%s.npy' % TAG)                      # run1 has own-side embeddings of pool games only (stage emb);
    e_pos = np.load(ep) if os.path.exists(ep) else own[np.sort(pos)][np.argsort(np.argsort(pos))]   # Kaggle runs embed every game
    assert (np.abs(np.asarray(e_pos, np.float32)).sum(1) > 0).all(), 'a positive side has no embedding'
    es = np.concatenate([np.asarray(e_pos, np.float32), np.asarray(opp[dis], np.float32)])
    S = (scale * cen(es) @ proto.T).astype(np.float32).reshape(nside, R, Q)
    np.save(os.path.join(OUT, 'score_enc%s.npy' % TAG), S)
    say('encoder prototype scores', S.shape)
    if TAG:
        return
    # ---- NB opening profiles (as s11): only sides of the question's colour are scored, the rest stay at -1e9
    tg, tmv = oppid.load_test()
    first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
    first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
    rows = np.concatenate([pos, dis])
    S = np.full((nside, R * Q), -1e9, np.float32)
    for black in (True, False):
        T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
        keep = is_b[gids] == black
        M = oppid.CondMatcher(T, gids[keep], prof_of_game[keep], R * Q, mu=MU_NB)
        sel = np.where(side_black == black)[0]
        okq = (qblack.ravel() == black)
        for s0 in range(0, len(sel), 2000):
            ii = sel[s0:s0 + 2000]
            sc = M.scores(rows[ii])
            sc[:, ~okq] = -1e9
            S[ii] = sc
        say('NB', 'B' if black else 'W', len(sel), 'sides')
        del M, T
    np.save(os.path.join(OUT, 'score_nb.npy'), S.reshape(nside, R, Q))
    np.savez(os.path.join(OUT, 'meta.npz'), qblack=qblack, side_black=side_black, n=n, qpid=d['pid'][:R])


def recall_table(S, owner_q, same, npos, title, fprs=(1e-3, 1e-4), mask=None):
    """S [sides, R, Q]; owner_q [npos, R] question index of each positive's owner in each draw. Per (draw, question): threshold = the
    (1 - fpr) quantile of the distractors' scores for that question; recall = share of its positives above it."""
    R, Q = S.shape[1], S.shape[2]
    dis = S[npos:]
    out = {}
    for fpr in fprs:
        k = max(1, int(round(fpr * len(dis))))
        thr = -np.partition(-dis, k - 1, axis=0)[k - 1]                  # [R, Q]: k-th largest distractor score
        hit = S[np.arange(npos)[:, None], np.arange(R)[None, :], owner_q] > thr[np.arange(R)[None, :], owner_q]   # [npos, R]
        for nm, m in (('same', same), ('other', ~same)):
            mm = m if mask is None else m & mask
            out[(fpr, nm)] = hit[mm].mean()
    print('%-34s same colour: %s | other colour: %s' % (title, ' / '.join('%.3f' % out[(f, 'same')] for f in fprs), ' / '.join('%.3f' % out[(f, 'other')] for f in fprs)), flush=True)
    return out


def owner_index(qpid, owner):
    """[npos, R]: the question index of each positive's owner in every draw (the question order differs per draw)."""
    out = np.stack([pd.Index(qpid[r]).get_indexer(owner) for r in range(qpid.shape[0])], 1)
    assert (out >= 0).all()
    return out


def stage_report():
    s = np.load(os.path.join(OUT, 'sets.npz'))
    m = np.load(os.path.join(OUT, 'meta.npz'))
    npos = len(s['pos'])
    qpid = m['qpid']
    owner_q = owner_index(qpid, s['owner'])
    same = s['same']
    enc = np.load(os.path.join(OUT, 'score_enc.npy'))
    nb = np.load(os.path.join(OUT, 'score_nb.npy'))
    print('recall of a player\'s other sides at false-match rates 1e-3 / 1e-4 per question (30,000 distractor sides)')
    recall_table(enc, owner_q, same, npos, 'encoder prototype (run1)')
    recall_table(nb, owner_q, same, npos, 'NB opening profile')
    valid = nb > -1e8
    # standardise with the distractors of valid (same-colour) pairs, then add: enc_z + gamma * nb_z
    ez = (enc - enc[npos:].mean()) / enc[npos:].std()
    nz = np.where(valid, (nb - nb[npos:][valid[npos:]].mean()) / nb[npos:][valid[npos:]].std(), 0.0)
    fit_players = set(np.sort(qpid[0])[np.random.default_rng(0).random(qpid.shape[1]) < 0.5])
    half = np.array([p in fit_players for p in s['owner']])                          # players: fit half / report half
    best = None
    for gam in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        comb = np.where(valid, ez + gam * nz, -1e9)
        r_fit = recall_table(comb, owner_q, same, npos, '  enc_z + %.2f nb_z (same colour only), fit half' % gam, mask=half)
        r_rep = recall_table(comb, owner_q, same, npos, '  enc_z + %.2f nb_z (same colour only), other half' % gam, mask=~half)
        if best is None or r_fit[(1e-4, 'same')] > best[1]:
            best = (gam, r_fit[(1e-4, 'same')], r_rep[(1e-4, 'same')], r_rep[(1e-3, 'same')])
    print('gamma chosen on the fit half: %.2f -> other half recall at 1e-4: %.3f, at 1e-3: %.3f' % (best[0], best[2], best[3]))
    extra = [a for a in sys.argv[2:]]
    for f in extra:                                                    # more matchers: name=path of a [sides, R, Q] array
        nm, path = f.split('=', 1)
        X = np.load(path)
        recall_table(X, owner_q, same, npos, nm)
        xz = (X - X[npos:].mean()) / X[npos:].std()
        for w in (0.5, 1.0, 2.0):
            recall_table(np.where(valid, ez + best[0] * nz + w * xz, ez + w * xz), owner_q, same, npos, '  enc + %.2f nb + %.1f %s, other half' % (best[0], w, nm), mask=~half)
    # by question size
    n = m['n'][0][owner_q[:, 0]]                                                     # size of the owner's question in draw 0 (mask per positive)
    comb = np.where(valid, ez + best[0] * nz, -1e9)
    for k in (5, 10, 15, 20):
        recall_table(comb, owner_q, same, npos, '  combined, question size %d' % k, mask=(n == k))
        recall_table(enc, owner_q, same, npos, '  encoder only, question size %d' % k, mask=(n == k))


if __name__ == '__main__':
    {'sets': stage_sets, 'emb': stage_emb, 'scores': stage_scores, 'report': stage_report}[sys.argv[1]]()
