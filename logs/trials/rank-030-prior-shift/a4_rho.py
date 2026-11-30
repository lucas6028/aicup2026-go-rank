"""rank-030 a4 (exploration, READS CALIB AND DEV LABELS): is the pairing table rho too flat or too sharp for the current
recogniser, and does the personal-profile threshold matter? Direction A is recomputed with idpipe's own functions for
rho ** gamma (rows renormalised so that the level-frequency-weighted mean lift stays 1) and for profile threshold thr;
the two weights (stack, A) are refitted on the other set each time.

    python -X utf8 logs/trials/rank-030-prior-shift/a4_rho.py
"""
import os
import sys

os.environ.setdefault('IDPIPE_TAG', '_e2dp')
os.environ.setdefault('IDPIPE_FIT', 'e2dp')
import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import idpipe  # noqa: E402
import evalkit as ek  # noqa: E402
import stacker  # noqa: E402

sys.path.insert(0, HERE)
import r30  # noqa: E402

CFG_OF = dict(calib='val', dev='xdev')
GAMMAS = (0.7, 1.0, 1.3, 1.6)
THRS = (0.8, 0.5)
out = {}
for s in ('calib', 'dev'):
    X = idpipe.Ctx(CFG_OF[s])
    P, PB = idpipe._load_params()
    X.classes()
    lab = X.load('idc_lab_%s.npz' % s)
    idx, val = lab['idx'][:, :idpipe.TOPM], lab['val'][:, :idpipe.TOPM]
    p, pn = idpipe.lab_probs(idx, val, P['a'], P['c0'])
    kappa = idpipe.fit_get()['pp']['kappa']
    c = X.cond[lab['rows']]
    d = X.draws(s, 8)
    gidx = np.full(X.N, -1)
    gidx[lab['rows']] = np.arange(len(lab['rows']))
    pos = gidx[d['gids']]
    for thr in THRS:
        Npp, pi0, nconf = idpipe.pp_tables(X, PB, thr)
        Pm = Npp.sum(0) + 0.5
        Pm /= Pm.sum(1, keepdims=True)                           # [4, 10] level frequency of recognised opponents per condition
        for gam in GAMMAS:
            rho = P['rho'] ** gam
            rho = rho / (rho * Pm[:, None, :]).sum(2, keepdims=True) * (P['rho'] * Pm[:, None, :]).sum(2, keepdims=True)
            full = idpipe.game_evidence_pp(p, pn, idx, X.plevel, c, rho, Npp, pi0, kappa)
            LLa = np.empty((8, d['n'].shape[1], 10))
            for r in range(8):
                g0, g1 = d['goff'][r], d['goff'][r + 1]
                LLa[r] = np.add.reduceat(full[pos[g0:g1]], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
            out[(s, thr, gam)] = LLa
            print('built', s, thr, gam, flush=True)
D = {s: r30.load(s) for s in ('calib', 'dev')}
ref = {s: np.abs(out[(s, 0.8, 1.0)] - D[s]['a']).max() for s in D}
print('thr 0.8, gamma 1 reproduces the stored LLa: max difference', ref)
for fit_on, ev in (('calib', 'dev'), ('dev', 'calib')):
    print('fit weights on %s -> score on %s' % (fit_on, ev))
    base = None
    for thr in THRS:
        for gam in GAMMAS:
            f = dict(D[fit_on], a=out[(fit_on, thr, gam)])
            e = dict(D[ev], a=out[(ev, thr, gam)])
            w = r30.fit_weights([f])
            z = e['s'] * w[0] + e['a'] * w[1]
            sc = r30.per_q(ek.decode_expscore(z), e['lab'])
            if (thr, gam) == (0.8, 1.0):
                base = sc
            out[('sc', ev, thr, gam)] = sc
            print('   thr %.1f gamma %.1f: fit CE %.4f | eval CE %.4f score %.4f | weights (%.2f, %.2f)' % (
                thr, gam, r30.ce(f['s'] * w[0] + f['a'] * w[1], f['lab']), r30.ce(z, e['lab']), sc.mean(), w[0], w[1]))
    for thr in THRS:
        for gam in GAMMAS:
            dl = out[('sc', ev, thr, gam)] - out[('sc', ev, 0.8, 1.0)]
            print('   thr %.1f gamma %.1f paired to (0.8, 1.0): %+.4f +- %.4f' % (thr, gam, dl.mean(), r30.boot(dl, D[ev]['pid'])))
