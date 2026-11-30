"""rank-015 permove: ResNet trunk with 10 rank-conditioned policy heads and a discriminative rank head.

One forward pass per position (the target player to move):
  gen  : logp[B, 10, 361] = log P(move | state, level) for each of the 10 levels (occupied points masked).
         Shared 3x3 conv -> P (pch channels); per level l: logits_l = lin_l(P) + out_l(relu(hid_l(P))), where
         lin_l is a 1x1 conv pch->1 and hid_l/out_l a private 1x1 MLP (pch->K->1), so each level has its own
         nonlinear read-out of the shared features.
  rank : 10 logits from [trunk features at the played point, P at the played point, global mean+max of the
         trunk]. It does not see the generative log-probs, so "generative" and "discriminative" stay separate
         evidence (combined later by the calibrator / stacker).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NLEV = 10
NPT = 361
MASK_FILL = -1e4


class Block(nn.Module):
    """Pre-activation residual block; with gpool, a KataGo-style global-pooling bias after the first conv."""

    def __init__(self, ch, gpool=False):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(ch)
        self.c1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.c2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.gp = nn.Linear(2 * ch, ch) if gpool else None

    def forward(self, x):
        h = self.c1(F.relu(self.bn1(x)))
        if self.gp is not None:
            g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
            h = h + self.gp(g)[:, :, None, None]
        return x + self.c2(F.relu(self.bn2(h)))


class PerMoveNet(nn.Module):
    def __init__(self, cin, ch=128, blocks=10, pch=64, khid=8, rhid=256, gpool_every=4, rdrop=0.0):
        super().__init__()
        self.cfg = dict(cin=cin, ch=ch, blocks=blocks, pch=pch, khid=khid, rhid=rhid, gpool_every=gpool_every,
                        rdrop=rdrop)
        self.stem = nn.Conv2d(cin, ch, 3, padding=1, bias=False)
        self.blocks = nn.Sequential(*[Block(ch, gpool=(gpool_every > 0 and i % gpool_every == gpool_every - 1))
                                      for i in range(blocks)])
        self.bn_out = nn.BatchNorm2d(ch)
        self.p_conv = nn.Conv2d(ch, pch, 3, padding=1, bias=False)
        self.p_bn = nn.BatchNorm2d(pch)
        self.p_lin = nn.Conv2d(pch, NLEV, 1)
        self.p_hid = nn.Conv2d(pch, NLEV * khid, 1)
        self.p_out = nn.Conv2d(NLEV * khid, NLEV, 1, groups=NLEV)
        self.r_mlp = nn.Sequential(nn.Linear(ch + pch + 2 * ch, rhid), nn.ReLU(), nn.Linear(rhid, rhid), nn.ReLU(),
                                   nn.Linear(rhid, NLEV))
        self.rdrop = rdrop                      # dropout on the rank-head input (functional: keeps checkpoint keys)

    def forward(self, x, label, legal, want_full=False):
        """x [B,cin,19,19]; label [B] played point; legal [B,361] bool.
        Returns lp_played [B,10] (fp32 log P(played | level)), rank_logits [B,10] (fp32) and, if want_full,
        logp [B,10,361]."""
        B = x.shape[0]
        f = F.relu(self.bn_out(self.blocks(self.stem(x))))
        p = F.relu(self.p_bn(self.p_conv(f)))
        logits = self.p_lin(p) + self.p_out(F.relu(self.p_hid(p)))
        logits = logits.float().view(B, NLEV, NPT).masked_fill(~legal[:, None, :], MASK_FILL)
        logp = F.log_softmax(logits, -1)
        lp_played = logp.gather(2, label.view(B, 1, 1).expand(B, NLEV, 1)).squeeze(2)
        ff = f.flatten(2)
        pf = p.flatten(2)
        at_f = ff.gather(2, label.view(B, 1, 1).expand(B, ff.shape[1], 1)).squeeze(2)
        at_p = pf.gather(2, label.view(B, 1, 1).expand(B, pf.shape[1], 1)).squeeze(2)
        r_in = torch.cat([at_f, at_p, ff.mean(2), ff.amax(2)], 1)
        if self.rdrop > 0:
            r_in = F.dropout(r_in, self.rdrop, self.training)
        rank_logits = self.r_mlp(r_in).float()
        if want_full:
            return lp_played, rank_logits, logp
        return lp_played, rank_logits
