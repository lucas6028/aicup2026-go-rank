"""rank-024 fpp pilot: identity-only measurements (no rank label is read).

    python -X utf8 src/fpp/pilot_eval.py evalid  data/fpp/pilot [n_games]
    python -X utf8 src/fpp/pilot_eval.py fewshot data/fpp/pilot [n_enrol]

evalid : held-out games of gallery players (the style encoder's val_gids): which class is playing? fpp alone,
         its quadratic (Fisher) approximation, the style encoder alone, and both added.
fewshot: direction-B shape. Each of the 400 calib players (never seen by the trunk, the head or U) is enrolled from
         n_enrol games of the question colour; other sides of the same player (same colour / other colour) are
         scored against all labelled players and all 400 enrolled ones. Reports the rank of the true player and
         recall at fixed false-match rates, where a false match is a side of ANOTHER calib player.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C  # noqa: E402

dev = torch.device('cuda')


def load(run):
    ck = torch.load(os.path.join(run, 'model.pt'), map_location='cpu', weights_only=False)
    trunk = C.load_trunk(ck['args']['trunk'], dev)
    head = C.Head(**ck['cfg']).to(dev)
    head.load_state_dict(ck['head'])
    head.eval()
    return trunk, head, ck['U'].to(dev), ck['names'], ck


@torch.no_grad()
def score_sides(trunk, head, bld, tab, mover, U, batch=384, want_ll=True):
    """tab: rows start, n_moves, hd; mover [N]. Returns dict: LL [N, X] (exact), g [N, d], n [N], ll0 [N], H [d, d]."""
    N, d = len(tab), U.shape[1]
    LL = torch.zeros(N, U.shape[0], device=dev, dtype=torch.float64) if want_ll else None
    g = torch.zeros(N, d, device=dev, dtype=torch.float64)
    n = torch.zeros(N, device=dev, dtype=torch.float64)
    ll0 = torch.zeros(N, device=dev, dtype=torch.float64)
    H = torch.zeros(d, d, device=dev, dtype=torch.float64)
    ss = C.SideStream(trunk, head, bld, tab['start'].to_numpy(), tab['n_moves'].to_numpy(), mover, tab['hd'].to_numpy(), dev, batch)
    t0, done = time.time(), 0
    for bi, (gi, base, G, label) in enumerate(ss):
        gs, l0, h = C.fisher_stats(base, G, label)
        g.index_add_(0, gi, gs.double())
        ll0.index_add_(0, gi, l0.double())
        n.index_add_(0, gi, torch.ones(len(gi), device=dev, dtype=torch.float64))
        H += h.double()
        if want_ll:
            LL.index_add_(0, gi, C.all_player_ll(base, G, label, U).double())
        done += len(gi)
        if bi % 100 == 0:
            print('   %d / %d positions, %.0f pos/s' % (done, len(ss), done / (time.time() - t0)), flush=True)
    return dict(LL=LL, g=g, n=n, ll0=ll0, H=H / n.sum())


def evalid(run, n_games=2000):
    trunk, head, U, names, ck = load(run)
    g = C.games_table()
    z = np.load(os.path.join(C.DATA, 'oppid', 'nnwc_sim_lab_val.npz'))
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(z['rows']), n_games, replace=False))
    tab = g.iloc[z['rows'][pick]]
    cls_of = {p: i for i, p in enumerate(names)}
    y = tab['player_id'].map(cls_of).to_numpy()
    assert (tab['part'] == 'gallery').all() and not np.isnan(y).any()
    y = torch.as_tensor(y.astype(np.int64), device=dev)
    bld = C.builder('train', dev)
    r = score_sides(trunk, head, bld, tab, tab['colour'].to_numpy(), U)
    LL, n = r['LL'], r['n']
    cnt = g.iloc[np.load(os.path.join(ck['args']['classes_from'], 'train_gids.npy'))]['player_id'].map(cls_of).value_counts().reindex(range(len(names))).fillna(0).to_numpy()
    lprior = torch.as_tensor(np.log(cnt + 1.0), device=dev)
    out = {}
    ar = torch.arange(len(y), device=dev)
    for nm, S in (('fpp', LL), ('fpp+prior', LL + lprior[None, :])):
        out[nm + '_top1'] = (S.argmax(1) == y).float().mean().item()
        out[nm + '_logpost'] = torch.log_softmax(S, 1)[ar, y].mean().item()
        out[nm + '_top50'] = (S.topk(50, 1).indices == y[:, None]).any(1).float().mean().item()
    out['adv_per_move'] = ((LL[ar, y] - r['ll0']) / n).mean().item()
    out['ll0_per_move'] = (r['ll0'] / n).mean().item()
    out['moves_per_side'] = n.mean().item()
    # quadratic approximation around u = 0
    Ud, H = U.double(), r['H']
    quad = r['g'] @ Ud.t() - 0.5 * n[:, None] * ((Ud @ H) * Ud).sum(1)[None, :]
    out['fisher_top1'] = ((quad + lprior[None, :]).argmax(1) == y).float().mean().item()
    out['fisher_vs_exact_corr'] = float(np.corrcoef(quad.flatten().cpu().numpy()[::97], (LL - r['ll0'][:, None]).flatten().cpu().numpy()[::97])[0, 1])
    # style encoder on the same games: its 50 candidates (player index of factorize order) and scores
    codes, uniq = pd.factorize(g['player_id'])
    f2c = torch.as_tensor(np.array([cls_of.get(p, -1) for p in uniq]), device=dev)
    cand = f2c[torch.as_tensor(z['idx'][pick].astype(np.int64), device=dev)]                  # [N, 50] class ids
    ev = torch.as_tensor(z['val'][pick], device=dev).double()
    assert (cand >= 0).all()
    hit = cand == y[:, None]
    out['enc_top1'] = hit[:, 0].float().mean().item()
    out['enc_top50'] = hit.any(1).float().mean().item()
    fl = (LL + lprior[None, :]).gather(1, cand)
    half = torch.as_tensor(rng.random(len(y)) < 0.5, device=dev)
    best = None
    for beta in (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0):
        S = ev + beta * fl
        lp = torch.where(hit, torch.log_softmax(S, 1), torch.zeros_like(S)).sum(1)          # log p of the truth among the 50
        ok = hit.any(1)
        a_fit = lp[ok & half].mean().item()
        t1 = (S.argmax(1)[:, None] == torch.arange(50, device=dev)[None, :]) & hit
        res = (beta, a_fit, t1.any(1)[~half].float().mean().item(), lp[ok & ~half].mean().item())
        if best is None or a_fit > best[1]:
            best = res
        print('   enc + %.2f * fpp: fit-half logp %.4f | other half top1 %.4f logp %.4f' % res)
    out['enc+fpp_beta'], out['enc+fpp_top1_otherhalf'] = best[0], best[2]
    out['enc_top1_otherhalf'] = hit[:, 0][~half].float().mean().item()
    out['fpp_among50_top1'] = ((fl.argmax(1)[:, None] == torch.arange(50, device=dev)[None, :]) & hit).any(1).float().mean().item()
    # by class size
    csz = cnt[y.cpu().numpy()]
    for lo, hi in ((5, 20), (20, 40), (40, 80), (80, 160), (160, 400), (400, 10 ** 6)):
        m = torch.as_tensor((csz >= lo) & (csz < hi), device=dev)
        if m.any():
            print('   class size %d-%d: n %d | fpp top1 %.3f | enc top1 %.3f' % (
                lo, hi, int(m.sum()), ((LL + lprior).argmax(1) == y)[m].float().mean().item(), hit[:, 0][m].float().mean().item()))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(run, 'evalid.json'), 'w'), indent=1)


def fit_u(base, G, label, mu, Lam, iters=25):
    """MAP fit of one player's vector on cached positions. base [n,361], G [n,d,361], label [n]."""
    u = mu.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([u], lr=1.0, max_iter=iters, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        lg = base + torch.einsum('d,ndp->np', u, G)
        loss = F.cross_entropy(lg, label, reduction='sum') + 0.5 * (u - mu) @ Lam @ (u - mu)
        loss.backward()
        return loss
    opt.step(closure)
    return u.detach()


def fewshot(run, n_enrol=10, n_test=12):
    trunk, head, U, names, ck = load(run)
    g = C.games_table()
    cp = pd.read_csv(os.path.join(C.ROOT, 'logs', 'trials', 'rank-015-permove', 'calib_players.csv'), dtype={'player_id': str})
    rng = np.random.default_rng(1)
    gc = g[(g['part'] == 'calib') & (g['hd'] <= 1)]
    by = {k: v.to_numpy() for k, v in gc.groupby(['player_id', 'color'])['gid']}
    enrol, test_rows, test_owner, test_same = [], [], [], []
    for pi, (p, c) in enumerate(zip(cp['player_id'], cp['colour'])):
        own = rng.permutation(by[(p, c)])
        enrol.append(np.sort(own[:n_enrol]))
        rest = own[n_enrol:n_enrol + n_test]
        other = rng.permutation(by.get((p, 'W' if c == 'B' else 'B'), np.zeros(0, np.int64)))[:n_test]
        test_rows += list(rest) + list(other)
        test_owner += [pi] * (len(rest) + len(other))
        test_same += [True] * len(rest) + [False] * len(other)
    bld = C.builder('train', dev)
    Ud = U.double()
    mu = Ud.mean(0)
    cov = torch.cov(Ud.t())
    Lam = torch.linalg.inv(cov + 1e-4 * torch.eye(len(mu), device=dev, dtype=torch.float64))
    print('enrolling %d players from %d games each ...' % (len(enrol), n_enrol), flush=True)
    UT = []
    t0 = time.time()
    for pi, rows in enumerate(enrol):
        tab = g.iloc[rows]
        ss = C.SideStream(trunk, head, bld, tab['start'].to_numpy(), tab['n_moves'].to_numpy(), tab['colour'].to_numpy(), tab['hd'].to_numpy(), dev, 2048)
        bs, Gs, ls = zip(*[(b, G, l) for _, b, G, l in ss])
        UT.append(fit_u(torch.cat(bs).double(), torch.cat(Gs).double(), torch.cat(ls), mu, Lam))
        if pi % 50 == 0:
            print('   %d enrolled, %.0f s' % (pi, time.time() - t0), flush=True)
    UT = torch.stack(UT)
    print('|u| enrolled %.3f, labelled %.3f' % (UT.norm(dim=1).mean().item(), Ud.norm(dim=1).mean().item()))
    tab = g.iloc[np.array(test_rows)]
    owner = torch.as_tensor(np.array(test_owner), device=dev)
    same = torch.as_tensor(np.array(test_same), device=dev)
    Uall = torch.cat([Ud, UT]).float()
    print('scoring %d test sides ...' % len(tab), flush=True)
    r = score_sides(trunk, head, bld, tab, tab['colour'].to_numpy(), Uall, batch=256)
    LL = r['LL']
    nl = U.shape[0]
    Llab, Lq = LL[:, :nl], LL[:, nl:]                                   # labelled players / the 400 enrolled
    ar = torch.arange(len(tab), device=dev)
    own_ll = Lq[ar, owner]
    out = {'n_enrol': n_enrol, 'sides': len(tab)}
    rank = (LL > own_ll[:, None]).sum(1)
    for nm, m in (('same_colour', same), ('other_colour', ~same)):
        out['top1_' + nm] = (rank[m] == 0).float().mean().item()
        out['top10_' + nm] = (rank[m] < 10).float().mean().item()
        out['adv_' + nm] = ((own_ll - r['ll0']) / r['n'])[m].mean().item()
    best_lab = Llab.max(1).values
    lse_lab = torch.logsumexp(Llab, 1)
    is_true = torch.zeros_like(Lq, dtype=torch.bool)
    is_true[ar, owner] = True
    for nm, S in (('vs_base', Lq - r['ll0'][:, None]), ('vs_bestlab', Lq - best_lab[:, None]), ('vs_lse_lab', Lq - lse_lab[:, None]),
                  ('vs_base_per_sqrtn', (Lq - r['ll0'][:, None]) / r['n'].sqrt()[:, None])):
        imp = S[~is_true]
        for sub, m in (('same', same), ('other', ~same)):
            tv = S[ar, owner][m]
            line = []
            for fpr in (1e-3, 1e-4, 1e-5):
                thr = torch.quantile(imp[torch.randperm(len(imp), device=dev)[:4_000_000]], 1 - fpr) if fpr > 1e-5 else imp.topk(max(1, int(len(imp) * fpr))).values[-1]
                rec = (tv > thr).float().mean().item()
                out['recall_%s_%s_fpr%g' % (nm, sub, fpr)] = rec
                line.append('%.3f' % rec)
            print('   %-18s %-5s recall at FPR 1e-3 / 1e-4 / 1e-5: %s' % (nm, sub, ' / '.join(line)))
    print(json.dumps({k: v for k, v in out.items() if not k.startswith('recall')}, indent=1))
    json.dump(out, open(os.path.join(run, 'fewshot_%d.json' % n_enrol), 'w'), indent=1)
    torch.save({'LL': LL.float().cpu(), 'owner': owner.cpu(), 'same': same.cpu(), 'll0': r['ll0'].cpu(), 'n': r['n'].cpu(),
                'g': r['g'].float().cpu(), 'UT': UT.cpu(), 'rows': np.array(test_rows)}, os.path.join(run, 'fewshot_%d.pt' % n_enrol))


if __name__ == '__main__':
    if sys.argv[1] == 'evalid':
        evalid(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2000)
    else:
        fewshot(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 10)
