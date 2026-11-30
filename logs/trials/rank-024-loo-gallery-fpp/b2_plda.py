"""rank-024 b2: a PLDA back-end for the encoder prototypes of direction B, on the b1 benchmark (identity only).

The rank-020 matcher scores a side against a question by the cosine of centred embeddings. A two-covariance PLDA
(embedding = player mean + game noise) weighs each direction by how much it varies between players relative to
within a player, and knows that a 5-game prototype is noisier than a 20-game one.

    x = y + e,  y ~ N(0, B) (player),  e ~ N(0, W) (game).  Question with n games and mean m:
    LLR(side x) = log N(x | n B (n B + W)^-1 m,  W + B (n B + W)^-1 W) - log N(x | 0, B + W)

W and B are estimated from games with a known player, in three ways (which players are in `fit` is the question):
    calib   pool games of the FIT HALF of the calib players (unseen by the encoder, like test players)
    val     the encoder's held-out games of gallery classes (seen players, unseen games)
    quest   the question games themselves, one question = one player (label-free; possible on test as well)
Reported on the other half of the calib players.

    b2_plda.py [dim=64]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', '..', '..', 'src')
sys.path.insert(0, SRC)
sys.path.insert(0, HERE)
import oppid  # noqa: E402
import stacker  # noqa: E402
from b1_bbench import OUT, RUN, TAG, R, recall_table, unit  # noqa: E402

OPTS = dict(kv.split('=', 1) for kv in sys.argv[1:])
t0 = time.time()
say = lambda *a: print('[%5.0fs]' % (time.time() - t0), *a, flush=True)  # noqa: E731


def fit_plda(X, cls, dim, shrink=0.0):
    """X [n, E] centred; cls [n] ints. Returns (P [E, dim] projection making W = I, lam [dim] between-player variances)."""
    u, inv, cnt = np.unique(cls, return_inverse=True, return_counts=True)
    means = np.zeros((len(u), X.shape[1]))
    np.add.at(means, inv, X)
    means /= cnt[:, None]
    Xw = X - means[inv]
    W = Xw.T @ Xw / max(1, len(X) - len(u))
    W = W + (shrink * np.trace(W) / len(W) + 1e-6) * np.eye(len(W))
    B = np.cov(means.T) - W * np.mean(1.0 / cnt)                                    # between = Cov(class means) - game noise in the means
    ew, ev = np.linalg.eigh(W)
    Wih = ev / np.sqrt(ew)[None, :]                                    # W^-1/2 (columns)
    lam, V = np.linalg.eigh(Wih.T @ B @ Wih)
    o = np.argsort(-lam)[:dim]
    return Wih @ V[:, o], np.maximum(lam[o], 1e-6)


def plda_scores(Xs, Mq, nq, lam):
    """Xs [S, D] sides, Mq [Q, D] question means, nq [Q] games; all projected (W = I, B = diag(lam)). -> [S, Q]"""
    k = (nq[:, None] * lam[None, :]) / (1.0 + nq[:, None] * lam[None, :])          # shrink factor per (q, d)
    m = k * Mq                                                                        # posterior mean
    v = 1.0 + lam[None, :] / (1.0 + nq[:, None] * lam[None, :])                       # predictive variance
    a = 1.0 / v
    s = -0.5 * ((Xs ** 2) @ a.T - 2.0 * Xs @ (m * a).T + ((m ** 2) * a).sum(1)[None, :] + np.log(v).sum(1)[None, :])
    s0 = -0.5 * ((Xs ** 2) @ (1.0 / (1.0 + lam)) + np.log(1.0 + lam).sum())
    return s - s0[:, None]


def main():
    import torch
    dim = int(OPTS.get('dim', 64))
    g, _ = oppid.load_train()
    part = g['player_id'].map(oppid.split_players()).to_numpy()
    pid, players = g['player_id'].factorize()
    s = np.load(os.path.join(OUT, 'sets.npz'))
    meta = np.load(os.path.join(OUT, 'meta.npz'))
    pos, dis, same = s['pos'], s['dis'], s['same']
    npos = len(pos)
    from b1_bbench import owner_index
    owner_q = owner_index(meta['qpid'], s['owner'])
    qpid = np.sort(meta['qpid'][0])
    half = np.random.default_rng(0).random(len(qpid)) < 0.5                           # per player: True = fit half (same split as b1)
    fit_set = set(qpid[half])
    rep = np.array([p not in fit_set for p in s['owner']])
    own = np.load(os.path.join(RUN, 'emb_train_own.npy'), mmap_mode='r')
    opp = np.load(os.path.join(RUN, 'emb_train_opp.npy'), mmap_mode='r')
    rs = np.random.default_rng(0).choice(np.where(part == 'gallery')[0], 50000, replace=False)
    MUc = np.asarray(opp[np.sort(rs)], np.float64).mean(0)
    cen = lambda x: np.asarray(x, np.float64) - MUc[None, :]  # noqa: E731     (no length normalisation before PLDA)
    d = stacker.calib_draws(R=200, seed=0)
    gids = d['gids'][:d['goff'][R]]
    n = d['n'][:R]
    Q = n.shape[1]
    prof_of_game = np.repeat(np.arange(R * Q), n.ravel())
    eq = cen(np.asarray(own[np.sort(gids)], np.float32)[np.argsort(np.argsort(gids))])
    es = cen(np.concatenate([np.asarray(np.load(os.path.join(OUT, 'emb_pos%s.npy' % TAG)), np.float32), np.asarray(opp[dis], np.float32)]))
    enc = np.load(os.path.join(OUT, 'score_enc%s.npy' % TAG))
    print('recall at false-match rates 1e-3 / 1e-4 per question, REPORT half of the calib players (%d positives)' % rep.sum())
    recall_table(enc, owner_q, same, npos, 'cosine of centred prototypes', mask=rep)
    # fit sets
    pool = pd.read_csv(stacker.CALIB_POOL)
    pool_gid = pool['gid'].to_numpy(np.int64)
    fit_players = fit_set
    mfit = pool['player_id'].isin(fit_players).to_numpy()
    Xc = cen(np.asarray(own[np.sort(pool_gid[mfit])], np.float32)[np.argsort(np.argsort(pool_gid[mfit]))])
    fits = {'calib fit-half pools (%d games, %d players)' % (mfit.sum(), len(fit_players)): (Xc, pid[pool_gid[mfit]])}
    vg = np.load(os.path.join(RUN, 'val_gids.npy'))
    ev = cen(np.asarray(own[np.sort(vg)], np.float32))
    okv = np.abs(ev + MUc[None, :]).sum(1) > 0
    fits['encoder held-out games of gallery classes (%d)' % okv.sum()] = (ev[okv], pid[np.sort(vg)][okv])
    q0 = prof_of_game < Q                                                              # the questions of draw 0, as on test
    fits['question games of draw 0, one question = one player (%d games)' % q0.sum()] = (eq[q0], prof_of_game[q0])
    for name, (X, c) in fits.items():
        for sh in (0.0, 0.1):
            for dm in sorted({dim, 32, 128}):
                P, lam = fit_plda(X, c, dm, shrink=sh)
                Xs = es @ P
                Mq = np.zeros((R * Q, dm))
                np.add.at(Mq, prof_of_game, eq @ P)
                Mq /= n.ravel()[:, None]
                S = plda_scores(Xs, Mq, n.ravel().astype(np.float64), lam).reshape(len(es), R, Q).astype(np.float32)
                recall_table(S, owner_q, same, npos, 'PLDA dim %3d shrink %.1f | %s' % (dm, sh, name[:28]), mask=rep)
                if sh == 0.0 and dm == dim and name.startswith('calib'):
                    np.save(os.path.join(OUT, 'score_plda%s.npy' % TAG), S)
                    print('   lambda (between/within variance) top 8: %s  median %.3f' % (np.round(lam[:8], 2), np.median(lam)))


if __name__ == '__main__':
    main()
