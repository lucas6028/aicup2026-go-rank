"""Step 15: a calibrated identity model for direction A, fitted on IDENTITY only (no rank label).

The two-number softmax of s5 (one slope on the combined score, one "nobody" offset) uses 13-15% of the opponent
sides with p > 0.5, although the identifier's first choice is right for 43% of held-out games. Here the
probability that candidate i IS the player is modelled with more of what is known about the match:

  candidate i (the encoder's 50 best):  encoder score, NB score, encoder gap to the encoder's best, NB gap to the
      best NB among the 50, "is the encoder's first choice", "is the NB's first choice", "both", log(profile games)
  nobody:  constant, best encoder score, best NB score, encoder gap 1st-2nd, NB gap 1st-2nd, "the two agree"

  P(i | side) = softmax over [w . phi_i for the 50 candidates, v . psi for nobody]

Fit: the own side of the encoder's held-out gallery games (player known). Every query is used twice: as it is
(target = the true player, or nobody if he is not among the 50), weight F_IN, and with the true player removed
from the list (target = nobody), weight 1 - F_IN: about 80% of real opponents are gallery players (section 2).
Players are split in two halves: fit on one, report on the other, then refit on all.

Output: idc<suf>_sim_lab_{calib,dev}.npz, idc<suf>_simtest_lab_test.npz (and _final_ / _simho_ when their inputs
exist) with idx = candidates best first and val = logit_i - logit_nobody, so that s5's softmax over
[a * val, c0] with a = 1, c0 = 0 is exactly this model.

    s15_idcal.py <run dir> <encoder prefix, e.g. nnwc_sim> [fin=0.8]
"""
import sys, os, json
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

RUN, REF = sys.argv[1], sys.argv[2]
OPTS = dict(kv.split('=', 1) for kv in sys.argv[3:])
F_IN = float(OPTS.get('fin', 0.8))
OUT = os.path.join(oppid.DATA, 'oppid')
IDC = REF.replace('nnwc', 'idc', 1)
torch.manual_seed(0)
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_of_pid = np.full(len(players), -1); cls_of_pid[pd.Index(players).get_indexer(classes)] = np.arange(len(classes))
tr = np.load(os.path.join(RUN, 'train_gids.npy'))
ngames = np.bincount(pid[tr], minlength=len(players)).astype(np.float64)       # profile size (encoder training games)


def load_pair(lab_file, nb_file):
    lab = dict(np.load(os.path.join(OUT, lab_file))); nb = np.load(os.path.join(OUT, nb_file))
    assert (lab['rows'] == nb['rows']).all()
    idx, nn = lab['idx'], lab['val'].astype(np.float64)
    nbs = np.take_along_axis(nb['score'], cls_of_pid[idx], 1).astype(np.float64)      # gather first: the dense table is large
    return lab['rows'], idx, nn, nbs


def features(idx, nn, nbs, norm=None):
    """phi [N, M, 8], psi [N, 6]. `nn` is sorted best first; masked candidates (-inf) are handled by `valid`."""
    valid = np.isfinite(nn)
    nn0 = np.where(valid, nn, np.nan)
    if norm is None:
        norm = dict(nn_mu=float(np.nanmean(nn0)), nn_sd=float(np.nanstd(nn0)), nb_mu=float(nbs.mean()), nb_sd=float(nbs.std()))
    zn = (np.where(valid, nn, norm['nn_mu']) - norm['nn_mu']) / norm['nn_sd']
    zb = (nbs - norm['nb_mu']) / norm['nb_sd']
    zb_v = np.where(valid, zb, -1e9)
    nn_best = zn[:, :1]
    nb_order = np.argsort(-zb_v, axis=1)
    nb_best = np.take_along_axis(zb_v, nb_order[:, :1], 1)
    nb_second = np.take_along_axis(zb_v, nb_order[:, 1:2], 1)
    is_nn1 = np.zeros_like(zn); is_nn1[:, 0] = 1.0
    is_nb1 = np.zeros_like(zn); is_nb1[np.arange(len(zn)), nb_order[:, 0]] = 1.0
    phi = np.stack([zn, zb, zn - nn_best, zb - nb_best, is_nn1, is_nb1, is_nn1 * is_nb1, np.log1p(ngames[idx]) - 4.0], 2)
    agree = (nb_order[:, 0] == 0).astype(np.float64)
    psi = np.stack([np.ones(len(zn)), nn_best[:, 0], nb_best[:, 0], zn[:, 0] - zn[:, 1], (nb_best - nb_second)[:, 0], agree], 1)
    return phi, psi, valid, norm


def logits(w, v, phi, psi, valid):
    li = (phi * w).sum(-1)
    li = torch.where(valid, li, torch.full_like(li, -1e9))
    return torch.cat([li, (psi * v).sum(-1, keepdim=True)], 1)                 # [N, M + 1], last = nobody


def fit(phi, psi, valid, pos, cover, steps=400):
    """pos: index of the true player in the list (if cover). Returns (w, v)."""
    N, M, _ = phi.shape
    P, S, V = (torch.as_tensor(x) for x in (phi, psi, valid))
    tgt_in = torch.as_tensor(np.where(cover, pos, M))
    V_out = V.clone(); V_out[torch.arange(N)[torch.as_tensor(cover)], torch.as_tensor(pos[cover])] = False   # true player removed
    tgt_out = torch.full((N,), M)
    w = torch.zeros(phi.shape[2], dtype=torch.float64, requires_grad=True)
    v = torch.zeros(psi.shape[1], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, v], lr=0.5, max_iter=steps, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        l_in = torch.nn.functional.cross_entropy(logits(w, v, P, S, V), tgt_in)
        l_out = torch.nn.functional.cross_entropy(logits(w, v, P, S, V_out), tgt_out)
        loss = F_IN * l_in + (1 - F_IN) * l_out + 1e-4 * ((w ** 2).sum() + (v ** 2).sum())
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach(), v.detach()


def report(w, v, phi, psi, valid, pos, cover, title):
    with torch.no_grad():
        lg = logits(w, v, torch.as_tensor(phi), torch.as_tensor(psi), torch.as_tensor(valid))
        p = torch.softmax(lg, 1).numpy()
    M = phi.shape[1]
    tgt = np.where(cover, pos, M)
    top = p[:, :M].argmax(1)
    ptop = p[np.arange(len(p)), top]
    right = cover & (top == pos)
    print(f'{title}: mean log p(truth) {np.log(p[np.arange(len(p)), tgt]).mean():.4f} | top-1 {right.mean():.4f} | mean top p {ptop.mean():.3f} | share top p > 0.5: {(ptop > 0.5).mean():.3f}, > 0.9: {(ptop > 0.9).mean():.3f}')
    print('   reliability (top p bin: share of queries, accuracy): ' + '  '.join(
        f'[{lo:.1f},{hi:.1f}) {((ptop >= lo) & (ptop < hi)).mean():.3f}/{right[(ptop >= lo) & (ptop < hi)].mean() if ((ptop >= lo) & (ptop < hi)).any() else float("nan"):.2f}'
        for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01))))


if 'model' in OPTS:                                          # apply a model fitted earlier (all-players gallery: test only)
    mj = json.load(open(os.path.join(HERE, OPTS['model'])))
    w, v, norm = torch.as_tensor(mj['w'], dtype=torch.float64), torch.as_tensor(mj['v'], dtype=torch.float64), mj['norm']
    print('applying', OPTS['model'], '(fitted with the validation gallery); no fitting here')
else:
    rows, idx, nn, nbs = load_pair(f'{REF}_lab_val.npz', 'nb_val.npz')
    truth = pid[rows]
    hit = idx == truth[:, None]
    cover, pos = hit.any(1), hit.argmax(1)
    phi, psi, valid, norm = features(idx, nn, nbs)
    half = (np.random.default_rng(0).random(len(players)) < 0.5)[truth]
    w, v = fit(phi[half], psi[half], valid[half], pos[half], cover[half])
    print(f'identity queries {len(rows)} (true player among the 50 candidates: {cover.mean():.3f}); F_IN = {F_IN}')
    report(w, v, phi[~half], psi[~half], valid[~half], pos[~half], cover[~half], 'held-out half of the players, true player present')
    w, v = fit(phi, psi, valid, pos, cover)
    names_phi = ['enc', 'nb', 'enc - best enc', 'nb - best nb', 'enc first', 'nb first', 'both first', 'log games']
    names_psi = ['const', 'best enc', 'best nb', 'enc gap 1-2', 'nb gap 1-2', 'agree']
    print('candidate weights: ' + ', '.join(f'{n} {x:+.3f}' for n, x in zip(names_phi, w.numpy())))
    print('nobody weights:    ' + ', '.join(f'{n} {x:+.3f}' for n, x in zip(names_psi, v.numpy())))
    json.dump(dict(w=w.numpy().tolist(), v=v.numpy().tolist(), norm=norm, f_in=F_IN, ref=REF), open(os.path.join(HERE, f's15_model_{IDC}.json'), 'w'))


for lab_file, nb_file, out in ((f'{REF}_lab_test.npz', 'nbF_test.npz', f'{IDC}_lab_test.npz'),) if REF.endswith('_final') else (
                              (f'{REF}_lab_calib.npz', 'nb_calib.npz', f'{IDC}_lab_calib.npz'),
                               (f'{REF}_lab_dev.npz', 'nb_dev.npz', f'{IDC}_lab_dev.npz'),
                               (f"{REF.replace('_sim', '_simtest')}_lab_test.npz", 'nb_test.npz', f"{IDC.replace('_sim', '_simtest')}_lab_test.npz"),
                               (f"{REF.replace('_sim', '_simho')}_lab_holdout.npz", 'nb_holdout.npz', f"{IDC.replace('_sim', '_simho')}_lab_holdout.npz")):
    if 'only' in OPTS and OPTS['only'] not in out:           # only=holdout: leave the calib / dev / test files as they are
        continue
    if not (os.path.exists(os.path.join(OUT, lab_file)) and os.path.exists(os.path.join(OUT, nb_file))):
        print('skip (missing)', lab_file)
        continue
    r, ix, n1, n2 = load_pair(lab_file, nb_file)
    ph, ps, va, _ = features(ix, n1, n2, norm)
    with torch.no_grad():
        lg = logits(w, v, torch.as_tensor(ph), torch.as_tensor(ps), torch.as_tensor(va)).numpy()
    rel = lg[:, :-1] - lg[:, -1:]
    o = np.argsort(-rel, axis=1)
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    ptop = p[:, :-1].max(1)
    np.savez(os.path.join(OUT, out), rows=r, idx=np.take_along_axis(ix, o, 1), val=np.take_along_axis(rel, o, 1).astype(np.float32))
    print(f'wrote {out}: {len(r)} sides | mean P(nobody) {p[:, -1].mean():.3f} | share top p > 0.5: {(ptop > 0.5).mean():.3f}, > 0.9: {(ptop > 0.9).mean():.3f}')
