"""rank-013 cnn_v2: shared pieces (packed-data access, GPU board rendering, symmetries, model).

Design (see logs/trials/rank-013-cnn-v2/notes.md):
- One example = one game, seen from the TARGET player's side (the player whose level is the label).
- Input planes, 19x19, float16, built on the GPU from the packed moves/cap arrays:
    128 board snapshots x 2 planes (own stones, opponent stones), stride 2 in moves:
      start block  = states 2, 4, ..., 128          (aligned to the opening; zero after the game ends)
      end block    = states n-126, ..., n-2, n      (aligned to the final position; empty before the start)
    + 4 constant planes: ones (board edge), target is black (= target to move in every start snapshot),
      target to move in every end snapshot (= opponent made the last move), HD[1] game (optional; zeros if off).
  HD >= 2 games (training only; their records lack the handicap stones, protocol Amendment A1) are left out of
  training and ival when HD is used.
  Two snapshots 2 moves apart show one own and one opponent move as new stones, so the move sequence is
  (almost) recoverable, while the plane count stays at 260 for games up to 256 moves.
- State t holds the stone of move i iff i < t <= cap[i] (cap = index of the move that removed it, n if never).
- 8-fold board symmetry: random per game in training, all 8 averaged at inference.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SRC not in sys.path:
    sys.path.insert(0, SRC)
import go_data  # noqa: E402

LEVELS = go_data.LEVELS
K = len(LEVELS)
SIZE, NPT, PASS = 19, 361, 361
KS = KE = 64                      # snapshots in the start / end block
STRIDE = 2
NSNAP = KS + KE
NCONST = 4
CIN = 2 * NSNAP + NCONST          # 260
LMAX = 448                        # >= longest game (445 train, 367 test)


def fast_settings(device=None):
    """(use fp16 autocast, use channels_last) for this GPU. GTX 16xx (TU116/117, no tensor cores): fp16 cuDNN is
    7-10x SLOWER than fp32 (bench.py: 27-39 vs 266 games/s), so fp32 NCHW there; tensor-core GPUs (T4): fp16 + NHWC."""
    if os.environ.get('FORCE_AMP'):                 # smoke-test the fp16 path on a GPU that would not choose it
        return True, True
    name = torch.cuda.get_device_name(device)
    if 'GTX 16' in name:
        return False, False
    return True, True


# ----------------------------------------------------------------------------- symmetries
def sym_perms():
    """[8, 362] int64: point p -> image of p under symmetry s (flip x if s >= 4, then s % 4 quarter turns).
    Index 361 (pass / padding) maps to itself."""
    out = np.empty((8, NPT + 1), np.int64)
    for s in range(8):
        for p in range(NPT):
            y, x = divmod(p, SIZE)
            if s & 4:
                x = SIZE - 1 - x
            for _ in range(s & 3):
                y, x = x, SIZE - 1 - y
            out[s, p] = y * SIZE + x
        out[s, NPT] = NPT
    return out


# ----------------------------------------------------------------------------- packed data
class Packed:
    """Moves / cap arrays of 'train' or 'test', loaded into RAM, plus a fixed-width batch gather."""

    def __init__(self, kind, data_dir):
        self.moves = np.load(os.path.join(data_dir, '%s_moves.npy' % kind))
        self.cap = np.load(os.path.join(data_dir, '%s_cap.npy' % kind))
        self.total = len(self.moves)

    def gather(self, start, n):
        """start, n: int64 [B]. Returns mv, cp int16 [B, L]; padding is PASS / -1 (never on a board)."""
        L = int(min(LMAX, (int(n.max()) + 31) // 32 * 32))
        ar = np.arange(L)
        valid = ar[None, :] < n[:, None]
        idx = np.where(valid, start[:, None] + ar[None, :], 0)
        mv = np.where(valid, self.moves[idx], PASS).astype(np.int16)
        cp = np.where(valid, self.cap[idx], -1).astype(np.int16)
        return mv, cp


class Renderer:
    """Builds the [B, CIN, 19, 19] float16 input on the GPU."""

    def __init__(self, device, half=True, channels_last=True):
        self.device, self.half, self.cl = device, half, channels_last
        self.perm = torch.as_tensor(sym_perms(), device=device)
        self.ks = torch.arange(1, KS + 1, device=device) * STRIDE                  # 2..128
        self.ke_off = (KE - 1 - torch.arange(KE, device=device)) * STRIDE          # 126..0

    def __call__(self, mv, cp, n, colour, sym, hd):
        """mv, cp: int [B, L] (cuda); n, colour (0 = target black, 1 = white), sym (0..7), hd (0/1): int [B]."""
        dev = self.device
        mv = mv.long()
        cp = cp.long()
        n = n.long()
        colour = colour.long()
        B, L = mv.shape
        i = torch.arange(L, device=dev)
        t = torch.cat([self.ks.expand(B, -1), n[:, None] - self.ke_off[None, :]], 1)       # [B, S] states
        t = torch.where(t <= n[:, None], t, torch.zeros_like(t))                             # start block past the end -> empty
        present = (i[None, None, :] < t[:, :, None]) & (cp[:, None, :] >= t[:, :, None])   # [B, S, L]
        own = (i[None, :] & 1) == colour[:, None]                                           # move i is black iff i even
        pt = torch.gather(self.perm[sym.long()], 1, mv)                                     # [B, L] symmetry applied
        col = torch.where(pt == PASS, torch.full_like(pt, 2 * NPT), pt + NPT * (~own).long())
        out = torch.zeros(B, NSNAP, 2 * NPT + 1, device=dev, dtype=torch.float32)   # fp32: native atomics
        out.scatter_add_(2, col[:, None, :].expand(B, NSNAP, L), present.to(torch.float32))
        dt = torch.float16 if self.half else torch.float32
        snaps = out[:, :, :2 * NPT].to(dt).reshape(B, 2 * NSNAP, SIZE, SIZE)
        last_by_target = ((n - 1) & 1) == colour
        const = torch.stack([torch.ones(B, device=dev),
                             (colour == 0).float(),
                             (~last_by_target).float(),
                             (hd == 1).float()], 1).to(dt)
        const = const[:, :, None, None].expand(B, NCONST, SIZE, SIZE)
        x = torch.cat([snaps, const], 1)
        return x.contiguous(memory_format=torch.channels_last) if self.cl else x.contiguous()


# ----------------------------------------------------------------------------- game tables
def load_train_table(meta_dir, data_dir, hd_csv=None):
    """Training-pool games with split (players_v2.csv), label, colour, hd (0 if unknown / not used; the input
    plane is hd == 1; callers drop hd >= 2 from training)."""
    import pandas as pd
    g = pd.read_csv(os.path.join(data_dir, 'train_games.csv'),
                    usecols=['gid', 'level', 'player_id', 'color', 'n_moves', 'start', 'h64'],
                    dtype={'player_id': str})
    p = pd.read_csv(os.path.join(meta_dir, 'players_v2.csv'), dtype={'player_id': str},
                    usecols=['player_id', 'split'])
    g = g.merge(p, on='player_id', how='left', validate='many_to_one')
    assert g['split'].notna().all(), 'players_v2.csv does not cover every training player'
    drop = os.path.join(meta_dir, 'train_drop.csv')
    if os.path.exists(drop):
        d = pd.read_csv(drop)
        g.loc[g.gid.isin(d.gid), 'split'] = 'drop'
    g['label'] = g['level'].map({lv: i for i, lv in enumerate(LEVELS)}).astype(np.int64)
    g['colour'] = (g['color'] == 'W').astype(np.int64)
    g['hd'] = 0
    if hd_csv:
        h = pd.read_csv(hd_csv)
        assert len(h) == len(g) and set(h.gid) == set(g.gid), 'train_hd.csv must cover every gid'
        g = g.drop(columns='hd').merge(h[['gid', 'hd']], on='gid', how='left', validate='one_to_one')
        assert (g['hd'] >= 0).all(), 'unexpected HD values %s' % sorted(g['hd'].unique())
    g['hd'] = g['hd'].astype(np.int64)
    return g.sort_values('gid').reset_index(drop=True)


def load_test_table(data_dir, use_hd):
    import pandas as pd
    t = pd.read_csv(os.path.join(data_dir, 'test_games.csv'),
                    usecols=['gid', 'question_id', 'k', 'color', 'n_moves', 'start', 'hd'])
    t['colour'] = (t['color'] == 'W').astype(np.int64)
    assert t['hd'].isin([0, 1]).all()
    t['hd'] = t['hd'].astype(np.int64) if use_hd else 0
    t['label'] = -1
    return t.sort_values('gid').reset_index(drop=True)


def split_ival(g, frac, seed):
    """Internal validation inside train_v2: `frac` of the train_v2 players of each level (seeded).
    Returns the set of ival player_ids. Used for checkpoint choice and temperature only (protocol section 3)."""
    rng = np.random.default_rng(seed)
    tv = g[g.split == 'train_v2'][['player_id', 'level']].drop_duplicates().sort_values('player_id')
    out = []
    for lv in LEVELS:
        ids = tv.loc[tv.level == lv, 'player_id'].to_numpy()
        k = max(1, int(round(frac * len(ids))))
        out.extend(rng.permutation(ids)[:k].tolist())
    return set(out)


# ----------------------------------------------------------------------------- model
class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        nn.init.zeros_(self.b2.weight)            # each block starts as the identity

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        return F.relu(x + self.b2(self.c2(y)))


class RankNet(nn.Module):
    """Residual trunk -> 1x1 conv -> mean+max pooling over the board -> MLP -> 10 logits.
    Pooling (no position-specific FC head) fits the symmetry augmentation."""

    def __init__(self, cin=CIN, ch=256, blocks=10, head=64, hidden=256, drop=0.3, ncls=K):
        super().__init__()
        self.cfg = dict(cin=cin, ch=ch, blocks=blocks, head=head, hidden=hidden, drop=drop, ncls=ncls)
        self.stem = nn.Sequential(nn.Conv2d(cin, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(*[Block(ch) for _ in range(blocks)])
        self.hconv = nn.Sequential(nn.Conv2d(ch, head, 1, bias=False), nn.BatchNorm2d(head), nn.ReLU(inplace=True))
        self.fc = nn.Sequential(nn.Linear(2 * head, hidden), nn.ReLU(inplace=True), nn.Dropout(drop),
                                nn.Linear(hidden, ncls))

    def forward(self, x):
        h = self.hconv(self.trunk(self.stem(x)))
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1).float()
        return self.fc(h)


def maybe_dp(model, enable=True):
    """nn.DataParallel over all visible GPUs when there are several (Kaggle's T4 VM has two); else the model.
    The wrapped module shares parameters/buffers with `model`, so state_dict and optimizer use `model`."""
    if enable and torch.cuda.is_available() and torch.cuda.device_count() > 1:
        return nn.DataParallel(model)
    return model


def param_groups(model, wd):
    decay, no = [], []
    for name, p in model.named_parameters():
        (no if p.ndim <= 1 else decay).append(p)
    return [{'params': decay, 'weight_decay': wd}, {'params': no, 'weight_decay': 0.0}]


# ----------------------------------------------------------------------------- batched prediction
@torch.no_grad()
def predict(model, packed, table, device, syms=(0,), batch=256, log_every=0, dp=1):
    """Per-game log-softmax for the rows of `table` (needs start, n_moves, colour, hd).
    Returns (logp_mean [N,10] renormalised mean over `syms`, logp_sym0 [N,10] or None).
    Leaves the model in eval mode (callers that train must call model.train())."""
    model.eval()
    net = maybe_dp(model, dp)
    amp, cl = fast_settings(device)
    render = Renderer(device, half=amp, channels_last=cl)
    st = table['start'].to_numpy(np.int64)
    nm = table['n_moves'].to_numpy(np.int64)
    co = table['colour'].to_numpy(np.int64)
    hd = table['hd'].to_numpy(np.int64)
    N = len(table)
    acc = np.zeros((N, K), np.float64)
    first = np.zeros((N, K), np.float32) if 0 in syms else None
    order = np.argsort(nm, kind='stable')          # similar lengths per batch -> less padding
    for bi, s0 in enumerate(range(0, N, batch)):
        idx = order[s0:s0 + batch]
        mv, cp = packed.gather(st[idx], nm[idx])
        mv_t = torch.as_tensor(mv, device=device)
        cp_t = torch.as_tensor(cp, device=device)
        n_t = torch.as_tensor(nm[idx], device=device)
        c_t = torch.as_tensor(co[idx], device=device)
        h_t = torch.as_tensor(hd[idx], device=device)
        tot = torch.zeros(len(idx), K, device=device, dtype=torch.float64)
        for s in syms:
            sym = torch.full((len(idx),), s, device=device, dtype=torch.long)
            x = render(mv_t, cp_t, n_t, c_t, sym, h_t)
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                lp = F.log_softmax(net(x).float(), 1)
            tot += lp.double()
            if s == 0 and first is not None:
                first[idx] = lp.cpu().numpy()
        acc[idx] = tot.cpu().numpy() / len(syms)
        if log_every and bi % log_every == 0:
            print('  predict %d / %d' % (s0 + len(idx), N), flush=True)
    acc = acc - np.logaddexp.reduce(acc, axis=1, keepdims=True)
    return acc.astype(np.float32), first


def game_metrics(logp, label, n_moves=None):
    """Per-game accuracy, NLL, expected-score per game; Spearman(expected level, n_moves) if given."""
    p = np.exp(logp)
    out = {'acc': float((logp.argmax(1) == label).mean()),
           'nll': float(-logp[np.arange(len(label)), label].mean())}
    if n_moves is not None:
        from scipy.stats import spearmanr
        ev = p @ np.arange(K)
        out['spearman_explevel_nmoves'] = float(spearmanr(ev, n_moves).correlation)
        out['spearman_label_nmoves'] = float(spearmanr(label, n_moves).correlation)
    return out


def player_score(logp, label, group):
    """Mean over (player, colour) groups of the competition score of argmax(mean logp of all their games)."""
    import pandas as pd
    df = pd.DataFrame(logp)
    df['g'] = group
    m = df.groupby('g').mean()
    lab = pd.Series(label).groupby(group).first().reindex(m.index).to_numpy()
    pred = m.to_numpy().argmax(1)
    d = np.abs(pred - lab)
    return float(np.where(d == 0, 1.0, np.where(d == 1, 1 / np.e, 0.0)).mean()), len(m)
