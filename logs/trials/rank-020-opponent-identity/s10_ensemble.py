"""Step 10: labelled candidates re-ranked by  encoder score + beta * NB opening score  -> prefix `ens...`.

beta is chosen on IDENTITY only: the own side of the encoder's held-out gallery games, where the player is known
(`<ref>_lab_val.npz` from s6, `nb_val.npz` from s9; the NB profiles exclude those games). No rank label is read.
Criterion: mean log-probability of the true player among the encoder's 50 candidates, at the best temperature.

Written (rows, idx = player index, val = combined score, best first):
    ens<suf>_sim_lab_{calib,dev}.npz, ens<suf>_simtest_lab_test.npz   from the encoder's 50 candidates + dense NB (s9)
    ens<suf>_sim_lab_poolB.npz                                         only with `poolb=1`: candidates = encoder
        top-12 united with NB top-30 (s13); encoder scores of the NB candidates are computed here from the
        embeddings; an encoder candidate outside the NB top-30 gets the 30th NB score (an upper bound).
With the pool-B file the prefix is complete: `s5_evidence.py joint ens<suf>_sim qfiles=nbq_sim ...` (no ref).
Without it use `ref=`: B, pool B and rho then stay those of the encoder-only run.

    s10_ensemble.py <run dir> <ref prefix, e.g. nnwc_sim> [beta=<fixed>] [poolb=1] [suffix=_ep1] [ckpt=best.pth]
"""
import sys, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid

RUN, REF = sys.argv[1], sys.argv[2]
OPTS = dict(kv.split('=', 1) for kv in sys.argv[3:])
OUT = os.path.join(oppid.DATA, 'oppid')
ENS = REF.replace('nnwc', 'ens', 1)
assert ENS != REF
g, _ = oppid.load_train()
pid, players = g['player_id'].factorize()
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
cls_pid = pd.Index(players).get_indexer(classes)
cls_of_pid = np.full(len(players), -1); cls_of_pid[cls_pid] = np.arange(len(classes))


def both(lab_file, nb_file):
    lab = np.load(os.path.join(OUT, lab_file)); nb = np.load(os.path.join(OUT, nb_file))
    assert (lab['rows'] == nb['rows']).all(), 'row order differs'
    idx, nn = lab['idx'], lab['val'].astype(np.float64)
    c = cls_of_pid[idx]
    assert (c >= 0).all()
    nbs = np.take_along_axis(nb['score'].astype(np.float64), c, 1)
    return lab['rows'], idx, nn, nbs


if 'beta' in OPTS:                                           # pipeline test only: skip the identity fit
    beta = float(OPTS['beta'])
else:
    rows, idx, nn, nbs = both(f'{REF}_lab_val.npz', 'nb_val.npz')
    truth = pid[rows]
    hit = idx == truth[:, None]
    cover = hit.any(1)
    pos = hit.argmax(1)
    ratio = nn[np.isfinite(nn)].std() / nbs.std()
    print(f'held-out identity queries {len(rows)}; true player among the encoder top-{idx.shape[1]}: {cover.mean():.4f}; score sd encoder {nn[np.isfinite(nn)].std():.3f} NB {nbs.std():.3f}')

    def ident(beta):
        s = nn + beta * nbs
        top1 = (s.argmax(1) == pos)[cover].sum() / len(rows)
        best = -np.inf
        for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            z = T * s
            z = z - z.max(1, keepdims=True)
            lp = z[np.arange(len(z)), pos] - np.log(np.exp(z).sum(1))
            best = max(best, lp[cover].mean())
        return top1, best

    res = []
    for k in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5):
        b = k * ratio
        t1, lp = ident(b)
        res.append((lp, b, k, t1))
        print(f'  beta {b:7.4f} (= {k:4.2f} x sd ratio): top-1 {t1:.4f}  mean log p(true player | candidates) {lp:.4f}', flush=True)
    print(f'  NB alone inside the candidate list: top-1 {(nbs.argmax(1) == pos)[cover].sum() / len(rows):.4f}')
    beta = max(res)[1]
print('beta used', beta, flush=True)

NBTAG = 'nbF' if REF.endswith('_final') else 'nb'            # all-players gallery: NB files from s9 / s13 FINAL
for lab_file, nb_file, out in ((f'{REF}_lab_test.npz', 'nbF_test.npz', f'{ENS}_lab_test.npz'),) if REF.endswith('_final') else (
                              (f'{REF}_lab_calib.npz', 'nb_calib.npz', f'{ENS}_lab_calib.npz'),
                               (f'{REF}_lab_dev.npz', 'nb_dev.npz', f'{ENS}_lab_dev.npz'),
                               (f"{REF.replace('_sim', '_simtest')}_lab_test.npz", 'nb_test.npz', f"{ENS.replace('_sim', '_simtest')}_lab_test.npz"),
                               (f"{REF.replace('_sim', '_simho')}_lab_holdout.npz", 'nb_holdout.npz', f"{ENS.replace('_sim', '_simho')}_lab_holdout.npz")):
    if not (os.path.exists(os.path.join(OUT, lab_file)) and os.path.exists(os.path.join(OUT, nb_file))):
        print('skip (missing)', lab_file)
        continue
    r, ix, n1, n2 = both(lab_file, nb_file)
    s = n1 + beta * n2
    o = np.argsort(-s, axis=1)
    np.savez(os.path.join(OUT, out), rows=r, idx=np.take_along_axis(ix, o, 1), val=np.take_along_axis(s, o, 1).astype(np.float32), beta=beta)
    changed = (np.take_along_axis(ix, o, 1)[:, 0] != ix[:, 0]).mean()
    print(f'wrote {out}: {len(r)} query sides, top candidate changed for {changed:.3f} of them')

if OPTS.get('poolb') == '1':
    import torch
    SUF = OPTS.get('suffix', '')
    ck = torch.load(os.path.join(RUN, OPTS.get('ckpt', 'best.pth')), map_location='cpu', weights_only=False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    W = torch.nn.functional.normalize(ck['model']['W'].float(), dim=1).to(dev)
    scale = ck['cfg']['scale']
    opp = np.load(os.path.join(RUN, f'emb_train_opp{SUF}.npy'), mmap_mode='r')
    # read the arrays once: an NpzFile re-reads the whole array from disk on every access
    lab = dict(np.load(os.path.join(OUT, f'{REF}_lab_poolB.npz'))); nbp = dict(np.load(os.path.join(OUT, f'{NBTAG}_poolB_top.npz')))
    rows = lab['rows']
    assert (rows == nbp['rows']).all()
    M = lab['idx'].shape[1]
    idx_o = np.zeros((len(rows), M), np.int32); val_o = np.zeros((len(rows), M), np.float32)
    for s0 in range(0, len(rows), 4096):
        sl = slice(s0, s0 + 4096)
        c_nn = torch.as_tensor(cls_of_pid[lab['idx'][sl]], device=dev)                    # [n, 12]
        v_nn = torch.as_tensor(lab['val'][sl], device=dev)
        c_nb = torch.as_tensor(nbp['idx'][sl].astype(np.int64), device=dev)               # [n, 30]
        v_nb = torch.as_tensor(nbp['val'][sl].astype(np.float32), device=dev)
        e = torch.as_tensor(np.asarray(opp[rows[sl]], np.float32), device=dev)
        nn_for_nb = scale * torch.einsum('ne,nke->nk', e, W[c_nb])                        # encoder score of the NB candidates
        same = c_nn[:, :, None] == c_nb[:, None, :]                                       # [n, 12, 30]
        nb_for_nn = torch.where(same.any(2), (same.float() * torch.nan_to_num(v_nb, neginf=0.0)[:, None, :]).sum(2), v_nb[:, -1:].expand(-1, M))
        comb = torch.cat([v_nn + beta * nb_for_nn, nn_for_nb + beta * v_nb], 1)
        comb[:, M:][same.any(1)] = -float('inf')                                          # NB candidates already in the encoder list
        comb = torch.nan_to_num(comb, nan=-float('inf'))
        cand = torch.cat([c_nn, c_nb], 1)
        v, i = comb.topk(M, dim=1)
        idx_o[sl] = cls_pid[torch.gather(cand, 1, i).cpu().numpy()]
        val_o[sl] = v.cpu().numpy()
    assert not (idx_o == pid[rows][:, None]).any(), 'a game target among its own candidates'
    np.savez(os.path.join(OUT, f'{ENS}_lab_poolB.npz'), rows=rows, idx=idx_o, val=val_o, beta=beta)
    print(f'wrote {ENS}_lab_poolB.npz: {len(rows)} sides; top candidate changed for {(idx_o[:, 0] != lab["idx"][:, 0]).mean():.3f}')
