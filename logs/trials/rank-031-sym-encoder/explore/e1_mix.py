"""E1 (exploration, val config, CALIB only): owner level from the OPPONENT side's frozen style embeddings,
trained end-to-end on pool B (games owned by val-gallery players; dev / holdout / calib owners never in training).

  M1  mixture over latent identities: pi = softmax([s * mean_m cos(e_m, W_m), c0]);  P(t) = sum_k pi_k softmax(theta[k, cond])_t
      W_m initialised at the encoders' classifier rows (+ K free rows), theta at a level-shaped profile.
  M0  plain MLP on [e_1, e_2, cond].
Reads calib labels for scoring only. No dev, no holdout, no test.
"""
import os, sys, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
R = r'C:\Users\ttsh1\code\ai-cup\aicup2026-go\Task2_Project'
sys.path.insert(0, os.path.join(R, 'src')); os.chdir(R)
import oppid, stacker, evalkit as ek
from scipy.optimize import minimize
T0 = time.time()
def say(*a): print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
dev = torch.device('cuda')
torch.manual_seed(0); np.random.seed(0)
MODE = sys.argv[1] if len(sys.argv) > 1 else 'm1'
K_EXTRA = int(os.environ.get('K_EXTRA', '0'))
EPOCHS = int(os.environ.get('EPOCHS', '8'))
RUNS = ['sid_val_d20', 'sid_val_w192']

g, _ = oppid.load_train()
N = len(g)
part = g['player_id'].map(oppid.split_players()).to_numpy()
pid, players = g['player_id'].factorize()
y = g['y'].to_numpy(); hd = g['hd'].to_numpy(); is_b = (g['color'] == 'B').to_numpy()
cond = np.where(hd == 0, 0, np.where(hd == 1, np.where(is_b, 1, 2), 3))
plevel = np.zeros(len(players), int); plevel[pid] = y
ppart = np.empty(len(players), object); ppart[pid] = part

classes = open(os.path.join(R, 'data', 'sid', RUNS[0], 'classes.txt')).read().split()
cls_pid = pd.Index(players).get_indexer(classes)
assert (ppart[cls_pid] == 'gallery').all()
C = len(classes)
Ws, scales = [], []
for run in RUNS:
    ck = torch.load(os.path.join(R, 'data', 'sid', run, 'best.pth'), map_location='cpu', weights_only=False)
    Ws.append(F.normalize(ck['model']['W'].float(), dim=1)); scales.append(ck['cfg']['scale'])
embs = [np.load(os.path.join(R, 'data', 'sid', run, 'emb_train_opp.npy'), mmap_mode='r') for run in RUNS]

# ---- training sides: pool B of the val gallery, HD <= 1; 4% of the gallery OWNERS held out for monitoring
rng = np.random.default_rng(0)
gal_players = np.flatnonzero(ppart == 'gallery')
mon = np.zeros(len(players), bool); mon[rng.choice(gal_players, int(0.04 * len(gal_players)), replace=False)] = True
poolB = np.flatnonzero((part == 'gallery') & (cond < 3))
tr = poolB[~mon[pid[poolB]]]; va = poolB[mon[pid[poolB]]]
calib_rows = pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64)
assert (part[calib_rows] == 'calib').all()
say('pool B train sides', len(tr), 'monitor sides', len(va), 'calib sides', len(calib_rows), 'classes', C)

def gpu_emb(rows):
    o = np.argsort(rows, kind='stable'); out = []
    for e in embs:
        a = np.empty((len(rows), 256), np.float16); a[o] = np.asarray(e[rows[o]])
        out.append(torch.as_tensor(a, device=dev))
    return out
Etr, Eva, Ecal = gpu_emb(tr), gpu_emb(va), gpu_emb(calib_rows)
ytr, yva = torch.as_tensor(y[tr], device=dev), torch.as_tensor(y[va], device=dev)
ctr, cva, ccal = [torch.as_tensor(cond[r], device=dev) for r in (tr, va, calib_rows)]
# owner-level prior of the training sides per condition (what the per-game evidence is divided by)
pri = np.zeros((3, 10))
np.add.at(pri, (cond[tr], y[tr]), 1); pri /= pri.sum(1, keepdims=True)
logpri = torch.as_tensor(np.log(pri), device=dev, dtype=torch.float32)

class M1(nn.Module):
    def __init__(s):
        super().__init__()
        s.W = nn.ParameterList([nn.Parameter(torch.cat([w, F.normalize(torch.randn(K_EXTRA, 256), dim=1)]) if K_EXTRA else w.clone()) for w in Ws])
        s.ls = nn.Parameter(torch.tensor(np.log(24.0)))
        s.c0 = nn.Parameter(torch.tensor(8.0))
        lev = torch.as_tensor(plevel[cls_pid])
        t = torch.arange(10)
        init = -0.9 * (t[None, :] - lev[:, None]).abs().float()                      # level-shaped profile
        th = torch.cat([init, torch.zeros(K_EXTRA + 1, 10)])[:, None, :].repeat(1, 3, 1)
        th[-1] = torch.as_tensor(np.log(pri), dtype=torch.float32)                  # 'nobody' row = the prior
        s.theta = nn.Parameter(th)
    def forward(s, es, c):
        z = 0
        for e, W in zip(es, s.W):
            z = z + e.float() @ F.normalize(W, dim=1).T
        z = s.ls.exp() * z / len(es)
        lg = torch.cat([z, s.c0.expand(len(z), 1)], 1)
        lpi = F.log_softmax(lg, 1)                                                 # [B, K+1]
        lth = F.log_softmax(s.theta, 2)                                            # [K+1, 3, 10]
        out = torch.empty(len(z), 10, device=z.device)
        for cc in range(3):
            m = c == cc
            if m.any():
                out[m] = torch.logsumexp(lpi[m][:, :, None] + lth[None, :, cc, :], 1)
        return out

class M0(nn.Module):
    def __init__(s, h=2048):
        super().__init__()
        s.net = nn.Sequential(nn.Linear(512 + 3, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1), nn.Linear(h, 10))
    def forward(s, es, c):
        x = torch.cat([es[0].float(), es[1].float(), F.one_hot(c, 3).float()], 1)
        return F.log_softmax(s.net(x), 1)

model = (M1() if MODE == 'm1' else M0()).to(dev)
if MODE == 'm1':
    opt = torch.optim.Adam([{'params': list(model.W), 'lr': float(os.environ.get('LRW', '2e-3'))},
                            {'params': [model.theta], 'lr': float(os.environ.get('LRT', '2e-2'))},
                            {'params': [model.ls, model.c0], 'lr': 1e-2}])
else:
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
BS = 2048
steps = EPOCHS * (len(tr) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[gp['lr'] for gp in opt.param_groups], total_steps=steps, pct_start=0.1)

@torch.no_grad()
def predict(es, c):
    model.eval(); out = []
    for i in range(0, len(c), 8192):
        out.append(model([e[i:i + 8192] for e in es], c[i:i + 8192]))
    return torch.cat(out)

def lsm(x): return x - np.logaddexp.reduce(x, -1, keepdims=True)
def ce(lp, lab): return float(-np.take_along_axis(lsm(lp), lab[..., None], -1).mean())

# ---- calib scoring harness (draws 0-7)
d = stacker.calib_draws(R=200, seed=0); R8 = 8
lab, nq, qpid = d['label'][:R8], d['n'][:R8], d['pid'][:R8]
S = lsm(np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R8].astype(np.float64))
A = np.load(os.path.join(oppid.DATA, 'oppid', 'val', 'LL_calib_e2dp.npz'))['LLa'][:R8]
gidx = np.full(N, -1); gidx[calib_rows] = np.arange(len(calib_rows))

def question_ll(gl):
    out = np.empty((R8, lab.shape[1], 10))
    for r in range(R8):
        g0, g1 = d['goff'][r], d['goff'][r + 1]
        pos = gidx[d['gids'][g0:g1]]; assert (pos >= 0).all()
        out[r] = np.add.reduceat(gl[pos], np.concatenate([[0], np.cumsum(nq[r])[:-1]]), axis=0)
    return out

def score(z): return np.stack([ek.per_question_score(ek.decode_expscore(z[r]), lab[r]) for r in range(R8)])
def boot(x, B=400):
    pl = np.unique(qpid); pi = np.searchsorted(pl, qpid); rg = np.random.default_rng(0)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(pl)); c = np.bincount(pi.ravel(), minlength=len(pl)).astype(float)
    ix = rg.integers(0, len(pl), (B, len(pl))); return float((s[ix].sum(1) / c[ix].sum(1)).std())
def fitw(parts):
    r = minimize(lambda p: ce(sum(w * x for w, x in zip(p, parts)), lab), np.ones(len(parts)), method='L-BFGS-B')
    return r.x
def report(tag, parts, ref=None):
    w = fitw(parts); z = sum(a * b for a, b in zip(w, parts)); e = score(z)
    t = '  %-28s w=%s CE %.4f score %.4f +- %.4f | n=5/10/15/20 %s' % (tag, np.round(w, 3), ce(z, lab), e.mean(), boot(e),
        ' / '.join('%.3f' % e[nq == k].mean() for k in (5, 10, 15, 20)))
    if ref is not None: t += ' | paired %+.4f +- %.4f' % ((e - ref).mean(), boot(e - ref))
    say(t); return e

def eval_calib(tag):
    gl = (predict(Ecal, ccal) - logpri[ccal]).double().cpu().numpy()
    Nw = question_ll(gl)
    say('CALIB after', tag)
    e0 = report('stack + A_old', [S, A])
    report('A_old alone', [A]); report('A_new alone', [Nw])
    report('stack + A_new', [S, Nw], e0)
    report('stack + A_old + A_new', [S, A, Nw], e0)
    return Nw

say('start', MODE, 'K_EXTRA', K_EXTRA)
lv = predict(Eva, cva); say('epoch 0 monitor CE %.4f (prior %.4f)' % (F.nll_loss(lv, yva).item(), F.nll_loss(logpri[cva], yva).item()))
if MODE == 'm1': eval_calib('init')
step = 0
for ep in range(EPOCHS):
    model.train(); perm = torch.randperm(len(tr), device=dev); tot = 0.0
    for i in range(0, len(tr) - BS + 1, BS):
        ix = perm[i:i + BS]
        loss = F.nll_loss(model([e[ix] for e in Etr], ctr[ix]), ytr[ix])
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item(); step += 1
    lv = predict(Eva, cva)
    say('epoch %d train CE %.4f | monitor (held-out owners) CE %.4f acc %.4f' % (ep + 1, tot / (len(tr) // BS), F.nll_loss(lv, yva).item(), (lv.argmax(1) == yva).float().mean().item()))
    if ep + 1 in (2, 4, EPOCHS): Nw = eval_calib('epoch %d' % (ep + 1))
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'e1_%s_k%d_calib_LLnew.npy' % (MODE, K_EXTRA)), Nw)
