"""rank-024 a2: does a per-CLASS tail anchor help direction A's identity model? (identity only, no rank label)

B2 gained from measuring a side against the question's own null tail. The analogue for direction A: every class row
has its own score distribution over unrelated sides ("generic" players score high on everything). rank-020's identity
calibration (s15) knows the gaps inside one side's candidate list and the class size, not the class's own tail.

Here: the s15 model is refitted on the encoder's held-out games (own side, player known) with two more candidate
features, the class's 99.9% quantile of encoder scores and of NB scores over 30,000 unrelated opponent sides.
Fit on one half of the players, report on the other half, with and without the new features.

    a2_classnorm.py
"""
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid  # noqa: E402

OUT = os.path.join(oppid.DATA, 'oppid')
RUN = os.path.join(oppid.DATA, 'sid', 'run1')
F_IN = 0.8
torch.manual_seed(0)
g, mv = oppid.load_train()
part = g['player_id'].map(oppid.split_players()).to_numpy()
pid, players = g['player_id'].factorize()
is_b = (g['color'] == 'B').to_numpy()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_of_pid = np.full(len(players), -1)
cls_of_pid[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
tr = np.load(os.path.join(RUN, 'train_gids.npy'))
ngames = np.bincount(pid[tr], minlength=len(players)).astype(np.float64)
lab = dict(np.load(os.path.join(OUT, 'nnwc_sim_lab_val.npz')))
nb = np.load(os.path.join(OUT, 'nb_val.npz'))
assert (lab['rows'] == nb['rows']).all()
rows, idx, nn = lab['rows'], lab['idx'], lab['val'].astype(np.float64)
nbs = np.take_along_axis(nb['score'], cls_of_pid[idx], 1).astype(np.float64)

# ---- per-class null tails from 30,000 unrelated opponent sides (the b1 distractor set: gallery games, label-free)
dis = np.load(os.path.join(OUT, 'bbench', 'sets.npz'))['dis']
ck = torch.load(os.path.join(RUN, 'best.pth'), map_location='cpu', weights_only=False)
W = torch.nn.functional.normalize(ck['model']['W'].float(), dim=1).numpy()
opp = np.load(os.path.join(RUN, 'emb_train_opp.npy'), mmap_mode='r')
Sd = ck['cfg']['scale'] * np.asarray(opp[dis], np.float32) @ W.T                      # [30000, C]
k = 30
enc_tail = -np.partition(-Sd, k - 1, axis=0)[k - 1]                                    # 99.9% quantile per class
enc_mu, enc_sd = Sd.mean(0), Sd.std(0)
del Sd
# NB tails: score the distractor sides (their opponent side) against the class profiles, as s9
K_OPEN, MU = 12, 3.0
tg, tmv = oppid.load_test()
first_tr = oppid.first_plies(mv, g['start'].to_numpy(), 2 * K_OPEN + 2)
first_te = oppid.first_plies(tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
in_train = np.zeros(len(g), bool)
in_train[tr] = True
nb_tail = np.zeros(len(classes))
nbd = np.zeros((len(dis), len(classes)), np.float32)
for black in (True, False):
    T = oppid.CondTokens([first_tr, first_te], black, K=K_OPEN)
    r = np.where(in_train & (is_b == black))[0]
    M = oppid.CondMatcher(T, r, cls_of_pid[pid[r]], len(classes), mu=MU)
    sel = np.where(~is_b[dis] == black)[0]
    for s0 in range(0, len(sel), 1000):
        ii = sel[s0:s0 + 1000]
        nbd[ii] = M.scores(dis[ii])
    del M, T
nb_tail = -np.partition(-nbd, k - 1, axis=0)[k - 1]
del nbd
print('class tails: encoder 99.9%% quantile mean %.2f sd %.2f (corr with log games %.2f); NB mean %.2f sd %.2f (corr %.2f)' % (
    enc_tail.mean(), enc_tail.std(), np.corrcoef(enc_tail, np.log1p(ngames[pd.Index(players).get_indexer(classes)]))[0, 1],
    nb_tail.mean(), nb_tail.std(), np.corrcoef(nb_tail, np.log1p(ngames[pd.Index(players).get_indexer(classes)]))[0, 1]))


def features(idx, nn, nbs, extra):
    valid = np.isfinite(nn)
    nn0 = np.where(valid, nn, np.nan)
    norm = dict(nn_mu=float(np.nanmean(nn0)), nn_sd=float(np.nanstd(nn0)), nb_mu=float(nbs.mean()), nb_sd=float(nbs.std()))
    zn = (np.where(valid, nn, norm['nn_mu']) - norm['nn_mu']) / norm['nn_sd']
    zb = (nbs - norm['nb_mu']) / norm['nb_sd']
    zb_v = np.where(valid, zb, -1e9)
    nn_best = zn[:, :1]
    nb_order = np.argsort(-zb_v, axis=1)
    nb_best = np.take_along_axis(zb_v, nb_order[:, :1], 1)
    nb_second = np.take_along_axis(zb_v, nb_order[:, 1:2], 1)
    is_nn1 = np.zeros_like(zn)
    is_nn1[:, 0] = 1.0
    is_nb1 = np.zeros_like(zn)
    is_nb1[np.arange(len(zn)), nb_order[:, 0]] = 1.0
    cols = [zn, zb, zn - nn_best, zb - nb_best, is_nn1, is_nb1, is_nn1 * is_nb1, np.log1p(ngames[idx]) - 4.0]
    c = cls_of_pid[idx]
    if 'tail' in extra:
        cols += [(enc_tail[c] - norm['nn_mu']) / norm['nn_sd'], (nb_tail[c] - norm['nb_mu']) / norm['nb_sd']]
    if 'musd' in extra:
        cols += [(enc_mu[c] - norm['nn_mu']) / norm['nn_sd'], enc_sd[c] / norm['nn_sd']]
    phi = np.stack(cols, 2)
    agree = (nb_order[:, 0] == 0).astype(np.float64)
    psi = np.stack([np.ones(len(zn)), nn_best[:, 0], nb_best[:, 0], zn[:, 0] - zn[:, 1], (nb_best - nb_second)[:, 0], agree], 1)
    return phi, psi, valid


def logits(w, v, phi, psi, valid):
    li = (phi * w).sum(-1)
    li = torch.where(valid, li, torch.full_like(li, -1e9))
    return torch.cat([li, (psi * v).sum(-1, keepdim=True)], 1)


def fit(phi, psi, valid, pos, cover, steps=400):
    N, M, _ = phi.shape
    P, S, V = (torch.as_tensor(x) for x in (phi, psi, valid))
    tgt_in = torch.as_tensor(np.where(cover, pos, M))
    V_out = V.clone()
    V_out[torch.arange(N)[torch.as_tensor(cover)], torch.as_tensor(pos[cover])] = False
    tgt_out = torch.full((N,), M)
    w = torch.zeros(phi.shape[2], dtype=torch.float64, requires_grad=True)
    v = torch.zeros(psi.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, v], lr=0.5, max_iter=steps, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = F_IN * torch.nn.functional.cross_entropy(logits(w, v, P, S, V), tgt_in) + (1 - F_IN) * torch.nn.functional.cross_entropy(
            logits(w, v, P, S, V_out), tgt_out) + 1e-4 * ((w ** 2).sum() + (v ** 2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), v.detach()


truth = pid[rows]
hit = idx == truth[:, None]
cover, pos = hit.any(1), hit.argmax(1)
half = (np.random.default_rng(0).random(len(players)) < 0.5)[truth]
for extra in ((), ('tail',), ('musd',), ('tail', 'musd')):
    phi, psi, valid = features(idx, nn, nbs, extra)
    w, v = fit(phi[half], psi[half], valid[half], pos[half], cover[half])
    with torch.no_grad():
        p = torch.softmax(logits(w, v, torch.as_tensor(phi[~half]), torch.as_tensor(psi[~half]), torch.as_tensor(valid[~half])), 1).numpy()
        Vo = valid[~half].copy()
        Vo[np.arange(len(Vo))[cover[~half]], pos[~half][cover[~half]]] = False
        po = torch.softmax(logits(w, v, torch.as_tensor(phi[~half]), torch.as_tensor(psi[~half]), torch.as_tensor(Vo)), 1).numpy()
    M = phi.shape[1]
    tgt = np.where(cover[~half], pos[~half], M)
    top = p[:, :M].argmax(1)
    ptop = p[np.arange(len(p)), top]
    right = cover[~half] & (top == pos[~half])
    print('features + %-14s | truth present: log p %.4f top-1 %.4f share top p > 0.5: %.3f (right among them %.3f), > 0.9: %.3f | truth removed: log p(nobody) %.4f, share with a top p > 0.5: %.3f' % (
        '+'.join(extra) or '(s15)', np.log(p[np.arange(len(p)), tgt]).mean(), right.mean(), (ptop > 0.5).mean(), right[ptop > 0.5].mean(), (ptop > 0.9).mean(),
        np.log(po[:, M]).mean(), (po[:, :M].max(1) > 0.5).mean()), flush=True)
    if extra:
        print('     new weights:', np.round(w.numpy()[8:], 3))
