"""rank-031 self-training teacher: who is the anonymous side of each pool-B game, given the OWNER's level?

    IDPIPE_TAG=_e2dp IDPIPE_FIT=e2dp IDPIPE_RUNS="<cfg>:<runs>" python -X utf8 src/sid/teacher.py <cfg> [--min-mass 0.5]

For every pool-B game of the config (owner = a gallery player, HD <= 1) the recogniser's 12 candidates for the anonymous
side (ens_lab_poolB) are re-weighted exactly as direction A weights them, read the other way round: the owner's level t
is known, so candidate k gets  p_k * rho[c, t, level_k] * profile_k[t]  ("nobody" keeps its mass). The side's own
contribution to k's profile is taken out first. Output data/oppid/<cfg>/teacher<tag>.npz:

    gid [M], cand [M, 12] (player_id index into `players`), prob [M, 12] (sums to 1 over the 12), mass [M] = 1 - P(nobody),
    players [P] (player_id strings), plus the plain recogniser's first candidate and probability for the record.

Kept: sides with mass >= --min-mass. Labels used: gallery owners' and gallery candidates' levels only (the config's
pool B never holds a game of the left-out part; asserted by the guards of idpipe). No dev / holdout / test label.
"""
import argparse
import os
import sys

import numpy as np

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC)
import idpipe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cfg')
    ap.add_argument('--min-mass', type=float, default=0.5)
    a = ap.parse_args()
    P, PB = idpipe._load_params()
    X = idpipe.Ctx(a.cfg)
    X.classes()
    pp = idpipe.fit_get('pp')['pp']
    labB = X.load('ens_lab_poolB.npz')
    idx, val, rows = labB['idx'][:, :idpipe.TOPM], labB['val'][:, :idpipe.TOPM], labB['rows']
    X.guard_lab(dict(rows=rows, idx=idx, val=val), 'ens_lab_poolB (as read by the teacher)', True)
    p, pn = idpipe.lab_probs(idx, val, PB['a'], PB['c0'])
    N, pi0, nconf = idpipe.pp_tables(X, PB, pp['thr'])
    kappa = pp['kappa']
    t = X.y[rows]
    c = X.cond[rows]
    keep = c < 3
    cf = idpipe.PP_FLIP[np.minimum(c, 3)]
    lev = X.plevel[idx]                                                  # [n, 12]
    rho = P['rho']
    lift = rho[np.minimum(c, 3)[:, None], t[:, None], lev]                # rho[c, owner level, candidate level]
    Ng_t = N[idx, cf[:, None], t[:, None]]                                # [n, 12] candidate's count at the owner's level
    Ng_s = N.sum(2)[idx, cf[:, None]]                                     # [n, 12] candidate's total count in that condition
    conf = p[:, 0] >= pp['thr']                                           # this side was counted for its first candidate: take it out
    own = np.where(conf, p[:, 0], 0.0)
    Ng_t[:, 0] = np.maximum(Ng_t[:, 0] - own, 0.0)
    Ng_s[:, 0] = np.maximum(Ng_s[:, 0] - own, 0.0)
    p0_t = pi0[cf[:, None], lev, t[:, None]]                              # [n, 12]
    ratio = (Ng_t + kappa * p0_t) / ((Ng_s + kappa) * p0_t)
    q = p * lift * ratio
    Z = q.sum(1) + pn
    mass = q.sum(1) / Z
    prob = q / np.maximum(q.sum(1, keepdims=True), 1e-300)
    m = keep & (mass >= a.min_mass)
    idpipe.guard(X.gal_player[X.pid[rows[m]]].all() and X.gal_player[idx[m]].all(), '%s teacher: owners and candidates are gallery players' % a.cfg)
    o = np.argsort(-prob[m], axis=1)
    out = dict(gid=rows[m], cand=np.take_along_axis(idx[m], o, 1).astype(np.int32), prob=np.take_along_axis(prob[m], o, 1).astype(np.float32),
               mass=mass[m].astype(np.float32), players=np.asarray(X.players).astype('U32'), plain_first=idx[m, 0].astype(np.int32), plain_p=p[m, 0].astype(np.float32))
    path = os.path.join(X.dir, 'teacher%s.npz' % idpipe.TAG)
    np.savez(path + '.tmp.npz', **out)
    os.replace(path + '.tmp.npz', path)
    top = out['prob'][:, 0] * out['mass']
    idpipe.say('%s teacher: %d pool-B sides (HD <= 1) | kept (mass >= %.2f): %d (%.1f%%) | first candidate with p >= 0.5: %d, >= 0.8: %d | '
               'plain recogniser p >= 0.5: %d, >= 0.8: %d | first candidate changed by the level for %.3f of the kept sides' % (
                   a.cfg, int(keep.sum()), a.min_mass, int(m.sum()), 100 * m.sum() / keep.sum(), int((top >= 0.5).sum()), int((top >= 0.8).sum()),
                   int((p[keep, 0] >= 0.5).sum()), int((p[keep, 0] >= 0.8).sum()), float((out['cand'][:, 0] != out['plain_first']).mean())))
    idpipe.say('wrote', path)


if __name__ == '__main__':
    main()
