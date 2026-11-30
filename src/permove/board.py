"""rank-015 permove: GPU-side board reconstruction from the packed move/capture arrays.

Packed format (src/go_data.py): per game, moves[i] = point y*19+x of move i (PASS = 361, never present in the
data), cap[i] = index of the move that removed that stone (n_moves if never). The stone of move i is on the
board in states i+1 .. cap[i], where state s is the board after s moves. Black plays the even moves.

A sample is (game start, move index t, target colour c) with t % 2 == c: the target player is to move in state t.
Input planes, all player-relative ("own" = the target player = the side to move):
    0 .. 2H-1      state t-h for h = 0..H-1: plane 2h own stones, plane 2h+1 opponent stones (empty if t-h < 0)
    2H .. 2H+NL-1  one-hot of move t-k for k = 1..NL (t-1 is the opponent's last move)
    then           ones (board mask), colour (1 if the target is white), move number t/300,
                   HD[1] flag (no komi, no stones), HD[n>=2] flag (training only; test has HD 0/1)
Symmetry: the 8 dihedral transforms are applied to the point index (moves, label) before scattering, so the
stone planes, last-move planes, legality mask and label all go through the same permutation.
"""
import numpy as np
import torch

SIZE = 19
NPT = 361
PASS = 361
H = 8          # history states
NL = 5         # last-move planes
NCONST = 5     # ones, colour, move number, hd==1, hd>=2
NPLANES = 2 * H + NL + NCONST


def sym_table():
    """[8, 362] int64: perm[k, p] = image of point p under symmetry k (PASS fixed). k bit0 transpose, bit1 flip x,
    bit2 flip y."""
    perm = np.zeros((8, NPT + 1), np.int64)
    for k in range(8):
        for p in range(NPT):
            y, x = divmod(p, SIZE)
            if k & 1:
                y, x = x, y
            if k & 2:
                x = SIZE - 1 - x
            if k & 4:
                y = SIZE - 1 - y
            perm[k, p] = y * SIZE + x
        perm[k, NPT] = PASS
    return perm


class Builder:
    """Holds the packed arrays on one device and turns (start, t, colour, sym, hd) batches into planes."""

    def __init__(self, moves, cap, device):
        self.dev = torch.device(device)
        self.moves = torch.as_tensor(np.asarray(moves, np.int16)).to(self.dev)
        self.cap = torch.as_tensor(np.asarray(cap, np.int16)).to(self.dev)
        self.perm = torch.as_tensor(sym_table()).to(self.dev)
        self.hh = torch.arange(H, device=self.dev)

    @torch.no_grad()
    def build(self, start, t, colour, sym=None, hd=None):
        """start, t, colour, sym, hd: [B] int64 tensors on the device (sym/hd default 0).
        Returns planes float32 [B, NPLANES, 19, 19], label [B] int64 (the played point, transformed),
        legal [B, 361] bool (empty points of state t, transformed)."""
        dev = self.dev
        B = t.shape[0]
        if sym is None:
            sym = torch.zeros(B, dtype=torch.long, device=dev)
        L = int(t.max().item()) + 1                     # window holds moves 0..t (move t is the label)
        ar = torch.arange(L, device=dev)
        idx = start[:, None] + torch.minimum(ar[None, :], t[:, None])   # positions past t repeat move t (masked)
        mv = self.moves[idx].long()
        cp = self.cap[idx].long()
        pt = self.perm[sym[:, None], mv]                # [B, L], PASS stays 361
        label = pt.gather(1, t[:, None]).squeeze(1)
        s = t[:, None] - self.hh[None, :]               # [B, H] state index of each history slot
        present = (ar[None, None, :] < s[:, :, None]) & (cp[:, None, :] >= s[:, :, None]) \
            & (mv[:, None, :] != PASS)                  # [B, H, L]
        opp = ((ar[None, :] & 1) != colour[:, None]).long()             # [B, L]
        plane = 2 * self.hh[None, :, None] + opp[:, None, :]            # [B, H, L]
        flat = plane * NPT + torch.where(pt == PASS, 0, pt)[:, None, :]
        out = torch.zeros(B, NPLANES * NPT, device=dev)
        out.scatter_add_(1, flat.reshape(B, -1), present.reshape(B, -1).float())
        # last-move one-hots
        for k in range(1, NL + 1):
            tk = t - k
            ok = tk >= 0
            p = pt.gather(1, tk.clamp(min=0)[:, None]).squeeze(1)
            ok = ok & (p != PASS)
            f = (2 * H + k - 1) * NPT + torch.where(ok, p, 0)
            out.scatter_add_(1, f[:, None], ok.float()[:, None])
        out = out.view(B, NPLANES, NPT)
        c0 = 2 * H + NL
        out[:, c0] = 1.0
        out[:, c0 + 1] = colour.float()[:, None]
        out[:, c0 + 2] = (t.float() / 300.0)[:, None]
        if hd is not None:
            out[:, c0 + 3] = (hd == 1).float()[:, None]
            out[:, c0 + 4] = (hd >= 2).float()[:, None]
        legal = (out[:, 0] + out[:, 1]) == 0
        return out.view(B, NPLANES, SIZE, SIZE), label, legal
