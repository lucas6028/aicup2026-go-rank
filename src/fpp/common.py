"""rank-024 fpp: factorised personal policy. Shared pieces.

Idea: P(move | position, player X) = softmax over points of  base(p) + u_X . G(p),
  base [361] and G [d, 361] come from a head on top of the FROZEN rank-015 permove trunk (never trained on calib,
  dev or holdout players), u_X [d] is one vector per player.
- Trained on labelled gallery players' own moves with the player's identity only (no rank label).
- The log-likelihood of one side of one game under EVERY player costs one trunk pass (the players only enter
  through u_X), so single-game identification over thousands of players is cheap.
- A player nobody trained on (a question's player) gets a u from 5-20 games by a small convex fit with the head
  frozen. That is what direction B needs.
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
ROOT = os.path.dirname(SRC)
DATA = os.path.join(ROOT, 'data')
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'permove'))
from board import Builder  # noqa: E402
from model import PerMoveNet  # noqa: E402

NPT = 361
NEG = -1e4


def load_trunk(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    m = PerMoveNet(**ck['cfg'])
    m.load_state_dict(ck['model'])
    m.eval().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def trunk_feats(m, x):
    """[B, ch + pch + 10, 19, 19]: trunk features, policy features and the 10 level-policy logits."""
    f = F.relu(m.bn_out(m.blocks(m.stem(x))))
    p = F.relu(m.p_bn(m.p_conv(f)))
    lv = m.p_lin(p) + m.p_out(F.relu(m.p_hid(p)))
    return torch.cat([f, p, lv], 1).float()


def feat_dim(m):
    return m.cfg['ch'] + m.cfg['pch'] + 10


class Head(nn.Module):
    def __init__(self, cin, d=64, hid=128, bhid=64):
        super().__init__()
        self.cfg = dict(cin=cin, d=d, hid=hid, bhid=bhid)
        self.bn = nn.BatchNorm2d(cin)
        self.b1 = nn.Conv2d(cin, bhid, 1)
        self.b2 = nn.Conv2d(bhid, 1, 1)
        self.g1 = nn.Conv2d(cin, hid, 1)
        self.g2 = nn.Conv2d(hid, d, 1)

    def forward(self, z, legal):
        """z [B, cin, 19, 19], legal [B, 361] bool -> base [B, 361] (illegal = NEG), G [B, d, 361] (illegal = 0)."""
        z = self.bn(z)
        base = self.b2(F.relu(self.b1(z))).flatten(1).masked_fill(~legal, NEG)
        G = self.g2(F.relu(self.g1(z))).flatten(2) * legal[:, None, :]
        return base, G


def games_table():
    """Every training game with player, colour (0 = black), hd, split part (gallery / calib / dev / holdout)."""
    import oppid
    g, _ = oppid.load_train()
    g['part'] = g['player_id'].map(oppid.split_players()).to_numpy()
    g['colour'] = (g['color'] == 'W').astype(np.int64)
    return g


def test_table():
    import oppid
    g, _ = oppid.load_test()
    g['colour'] = (g['color'] == 'W').astype(np.int64)
    return g


def builder(kind, device):
    mv = np.load(os.path.join(DATA, '%s_moves.npy' % kind))
    cp = np.load(os.path.join(DATA, '%s_cap.npy' % kind))
    return Builder(mv, cp, device)


def side_positions(n_moves, colour):
    """All (row, t) with t = colour, colour + 2, ... < n_moves, for arrays of games (the mover's own moves)."""
    n_moves = np.asarray(n_moves, np.int64)
    colour = np.asarray(colour, np.int64)
    cnt = (n_moves - colour + 1) // 2
    gi = np.repeat(np.arange(len(n_moves)), cnt)
    off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    return gi, colour[gi] + 2 * off


class SideStream:
    """Batches of positions of given sides -> (side index, base, G, label). mover = colour of the side scored."""

    def __init__(self, trunk, head, bld, start, n_moves, mover, hd, device, batch=512, max_t=None, every=1):
        self.trunk, self.head, self.bld, self.dev, self.batch = trunk, head, bld, device, batch
        gi, t = side_positions(n_moves, mover)
        keep = np.ones(len(t), bool)
        if max_t:
            keep &= t < max_t
        if every > 1:
            keep &= ((t // 2) % every) == 0
        self.gi, self.t = gi[keep], t[keep]
        self.start, self.mover, self.hd = (np.asarray(a, np.int64) for a in (start, mover, hd))

    def __len__(self):
        return len(self.t)

    @torch.no_grad()
    def __iter__(self):
        T = lambda a: torch.as_tensor(a, device=self.dev)  # noqa: E731
        for i in range(0, len(self.t), self.batch):
            gi = self.gi[i:i + self.batch]
            x, label, legal = self.bld.build(T(self.start[gi]), T(self.t[i:i + self.batch]), T(self.mover[gi]), None, T(self.hd[gi]))
            base, G = self.head(trunk_feats(self.trunk, x), legal)
            yield T(gi), base, G, label


@torch.no_grad()
def all_player_ll(base, G, label, U, chunk=16):
    """log P(label | position, player) for every row of U: [B, n_players]. Exact (full softmax per player)."""
    out = []
    for i in range(0, len(base), chunk):
        b, g, y = base[i:i + chunk], G[i:i + chunk], label[i:i + chunk]
        lg = b[:, None, :] + torch.einsum('xd,bdp->bxp', U, g)                 # [b, X, 361]
        out.append(lg.gather(2, y[:, None, None].expand(-1, U.shape[0], 1)).squeeze(2) - torch.logsumexp(lg, 2))
    return torch.cat(out, 0)


@torch.no_grad()
def fisher_stats(base, G, label):
    """Per position: score vector g = G[label] - E_pi0[G] ([B, d]) and base log-lik ([B]); also E for a Hessian."""
    lp0 = F.log_softmax(base, 1)
    p0 = lp0.exp()
    Eg = torch.einsum('bp,bdp->bd', p0, G)
    gl = G.gather(2, label[:, None, None].expand(-1, G.shape[1], 1)).squeeze(2)
    H = torch.einsum('bp,bdp,bep->de', p0, G, G) - Eg.t() @ Eg                # sum over the batch of Cov_pi0[G]
    return gl - Eg, lp0.gather(1, label[:, None]).squeeze(1), H
