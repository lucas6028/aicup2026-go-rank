"""Step 6: the same score files as s4, from the style-encoder embeddings (src/sid) instead of the NB matcher.

    s6_nn_scores.py <run dir> <mode> <variant>
      mode    sim | simtest | final      (as in s4_scores.py)
      variant w  labelled candidates = the trained cosine classifier rows (sim / simtest only: 6,452 classes)
              p  labelled candidates = prototypes (normalised mean embedding of each gallery player's own games);
                 works for players the encoder never trained on, so it is the only choice for mode final

score = scale * cosine. Question profiles are always prototypes of the question's games.
Outputs data/oppid/nn<variant>_<mode>_*.npz in the s4 format (lab_*: rows, idx, val; q_*: rows, qi, qv, pid, label, n, black).
Label-free. Holdout is not touched.
"""
import sys, os, time
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import oppid, evalkit as ek, stacker

RUN, MODE, VAR = sys.argv[1], sys.argv[2], sys.argv[3]
assert MODE in ('sim', 'simtest', 'simho', 'final') and VAR in ('w', 'p')
if MODE == 'simho':
    assert os.environ.get('HOLDOUT_FINAL') == '1', 'simho touches holdout: only for the single final run (set HOLDOUT_FINAL=1)'
OUT = os.path.join(oppid.DATA, 'oppid')
TOPM, R_B = 12, 20
t0 = time.time()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def say(*a):
    print(f'[{time.time() - t0:6.0f}s]', *a, flush=True)


g, _ = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
pid, players = g['player_id'].factorize()
tg, _ = oppid.load_test()
SUF = sys.argv[4] if len(sys.argv) > 4 else ''              # embedding file suffix, e.g. _ep3 (early checkpoint)
CKPT = sys.argv[5] if len(sys.argv) > 5 else 'best.pth'
ANYCOL = os.environ.get('SID_ANYCOL') == '1'             # direction B: also match sides of the colour the question lacks
TAG = f"nn{VAR}{'x' if ANYCOL else ''}{'c' if os.environ.get('SID_CENTER', '1') == '1' else ''}{SUF}"
ck = torch.load(os.path.join(RUN, CKPT), map_location='cpu', weights_only=False)
scale = ck['cfg']['scale']
classes = [l.strip() for l in open(os.path.join(RUN, 'classes.txt')) if l.strip()]
own = np.load(os.path.join(RUN, f'emb_train_own{SUF}.npy'), mmap_mode='r') if MODE != 'final' else None   # final: test prototypes only
opp = np.load(os.path.join(RUN, f'emb_train_opp{SUF}.npy'), mmap_mode='r')
if MODE in ('simtest', 'final'):
    t_own = np.load(os.path.join(RUN, f'emb_test_own{SUF}.npy'), mmap_mode='r')
    t_opp = np.load(os.path.join(RUN, f'emb_test_opp{SUF}.npy'), mmap_mode='r')
E = opp.shape[1]
print('checkpoint', CKPT, 'epoch', ck.get('epoch'), 'tag', TAG, flush=True)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


# Prototype matching uses CENTRED embeddings: all embeddings share a large common component (median cosine between
# a question prototype and an unrelated side was 0.72 at epoch 1), which would otherwise dominate every prototype.
# The centre is the mean opponent-side embedding of 50k gallery games (label-free). The trained classifier rows
# (variant w) are matched with the raw embeddings, as in training.
CENTER = os.environ.get('SID_CENTER', '1') == '1'
_rs = np.random.default_rng(0).choice(np.where(part == 'gallery')[0], 50000, replace=False)
MU = np.asarray(opp[np.sort(_rs)], np.float32).mean(0) if CENTER else np.zeros(E, np.float32)


def cen(x):
    return unit(np.asarray(x, np.float32) - MU[None, :])


# ---------------------------------------------------------------- labelled candidates
gallery = np.ones(N, bool) if MODE == 'final' else (part == 'gallery')
if VAR == 'w':
    assert MODE != 'final' or len(classes) > 7000, 'mode final with variant w needs an all-players encoder run'
    cand_pid = pd.Index(players).get_indexer(classes)                 # class -> player index
    assert (cand_pid >= 0).all()
    Wc = unit(ck['model']['W'].numpy().astype(np.float32))
else:
    rows = np.where(gallery & (g['hd'] <= 1).to_numpy())[0]
    cnt = np.bincount(pid[rows], minlength=len(players))
    sums = np.zeros((len(players), E), np.float32)
    for s in range(0, len(rows), 100000):
        r = rows[s:s + 100000]
        np.add.at(sums, pid[r], cen(own[r]))
    cand_pid = np.where(cnt >= 3)[0]
    Wc = unit(sums[cand_pid])
say('labelled candidates', len(cand_pid), 'variant', VAR)
col_of_pid = np.full(len(players), -1); col_of_pid[cand_pid] = np.arange(len(cand_pid))
Wt = torch.as_tensor(Wc, device=dev)

# ---------------------------------------------------------------- question sets (identical to s4)
qsets, extra = {}, {}
if MODE == 'sim':
    sim_players, qsets['gsim'] = oppid.gsim_draws(g, part, R=R_B)
    cd = stacker.calib_draws(R=200, seed=0)
    dd = ek.make_draws('dev', R=200)
    for name, d in (('calib', cd), ('dev', dd)):
        qsets[name] = dict(pid=d['pid'][:R_B], label=d['label'][:R_B], n=d['n'][:R_B], gids=d['gids'][:d['goff'][R_B]], goff=d['goff'][:R_B + 1])
    extra = {'calib': pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64), 'dev': np.unique(dd['gids'])}
elif MODE == 'simho':
    hd_ = ek.make_draws('holdout', R=200)
    qsets['holdout'] = dict(pid=hd_['pid'][:R_B], label=hd_['label'][:R_B], n=hd_['n'][:R_B], gids=hd_['gids'][:hd_['goff'][R_B]], goff=hd_['goff'][:R_B + 1])
    extra = {'holdout': np.unique(hd_['gids'])}
    assert (part[extra['holdout']] == 'holdout').all()
else:
    q = tg.sort_values(['question_id', 'k'])
    grp = q.groupby('question_id', sort=False)
    qid = list(grp.groups.keys())
    qsets['test'] = dict(pid=np.array([qid]), label=np.full((1, len(qid)), -1), n=np.array([[len(grp.get_group(x)) for x in qid]]),
                         gids=N + q['gid'].to_numpy(np.int64), goff=np.array([0, len(q)]))
    extra = {'test': N + tg['gid'].to_numpy(np.int64)}


def emb_own(rows):
    rows = np.asarray(rows)
    out = np.empty((len(rows), E), np.float32)
    m = rows < N
    out[m] = own[np.sort(rows[m])][np.argsort(np.argsort(rows[m]))] if m.any() else 0
    if (~m).any():
        out[~m] = t_own[rows[~m] - N]
    return out


def emb_opp(rows):
    rows = np.asarray(rows)
    if (rows < N).all():
        return np.asarray(opp[rows], np.float32)
    assert (rows >= N).all()
    return np.asarray(t_opp[rows - N], np.float32)


pid_all = np.concatenate([pid, np.full(len(tg), -1)])
poolB = np.where(gallery)[0]
lab_sets = dict(extra)
if MODE not in ('simtest', 'simho'):
    lab_sets['poolB'] = poolB
if MODE == 'sim' and VAR == 'w' and os.path.exists(os.path.join(RUN, 'val_gids.npy')):
    # identity queries with a known answer: the OWN side of the encoder's held-out games, nothing masked.
    # Used only to weight the NB opening scores against the encoder's (s10), never with a rank label.
    lab_sets['val'] = np.load(os.path.join(RUN, 'val_gids.npy'))
TOPS = 50                                                 # candidates kept for the small query sets (pool B keeps TOPM)
for name, rows in lab_sets.items():
    k_keep = TOPM if name == 'poolB' else TOPS
    idx = np.zeros((len(rows), k_keep), np.int32); val = np.zeros((len(rows), k_keep), np.float32)
    for s in range(0, len(rows), 8192):
        r = rows[s:s + 8192]
        eo = emb_own(r) if name == 'val' else emb_opp(r)
        S = scale * torch.as_tensor(cen(eo) if VAR == 'p' else eo, device=dev) @ Wt.T
        if name != 'val':
            tp = col_of_pid[np.where(pid_all[r] >= 0, pid_all[r], 0)]
            m = (pid_all[r] >= 0) & (tp >= 0)
            S[torch.as_tensor(np.where(m)[0], device=dev), torch.as_tensor(tp[m], device=dev)] = -float('inf')   # opponent != target
        v, i = S.topk(k_keep, dim=1)
        idx[s:s + 8192] = cand_pid[i.cpu().numpy()]; val[s:s + 8192] = v.cpu().numpy()
    np.savez(os.path.join(OUT, f'{TAG}_{MODE}_lab_{name}.npz'), rows=rows, idx=idx, val=val)
    say('labelled pass', name, len(rows))

side_black_of = np.concatenate([(g['color'] == 'B').to_numpy(), (tg['color'] == 'B').to_numpy()])
for name, d in qsets.items():
    R, Q = d['n'].shape
    gflat = d['gids']
    qidx_of_game = np.repeat(np.arange(R * Q), d['n'].ravel())
    sums = np.zeros((R * Q, E), np.float32)
    np.add.at(sums, qidx_of_game, cen(emb_own(gflat)))
    proto = torch.as_tensor(unit(sums), device=dev).reshape(R, Q, E)
    qcol = side_black_of[gflat[np.concatenate([[0], np.cumsum(d['n'].ravel())[:-1]])]].reshape(R, Q)
    qcol_t = torch.as_tensor(qcol, device=dev)
    qi = np.full((len(poolB), R, 2), -1, np.int16); qv = np.full((len(poolB), R, 2), -1e9, np.float32)
    opp_black = ~side_black_of[poolB]                                # colour of the anonymous opponent's side
    for s in range(0, len(poolB), 4096):
        e = torch.as_tensor(cen(emb_opp(poolB[s:s + 4096])), device=dev)
        ob = torch.as_tensor(opp_black[s:s + 4096], device=dev)
        S = scale * torch.einsum('ne,rqe->nrq', e, proto)                       # [n, R, Q]
        if not ANYCOL:
            S = S.masked_fill(ob[:, None, None] != qcol_t[None], -1e9)          # the question's colour = the opponent's colour
        v, i = S.topk(2, dim=2)
        qi[s:s + 4096] = i.cpu().numpy(); qv[s:s + 4096] = v.cpu().numpy()
    qi[qv < -1e8] = -1
    np.savez(os.path.join(OUT, f'{TAG}_{MODE}_q_{name}.npz'), rows=poolB, qi=qi, qv=qv, pid=d['pid'], label=d['label'], n=d['n'], black=qcol)
    say('question pass', name, R * Q, 'profiles')
say('saved')
