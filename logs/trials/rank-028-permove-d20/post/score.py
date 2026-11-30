"""rank-028 post: score the TAG stack against the frozen stack on dev and calib (THIS READS DEV AND CALIB LABELS).

    python -X utf8 logs/trials/rank-028-permove-d20/post/score.py TAG

Draws 0-7 (those of direction A's files), expected-score decoder (primary, as S018) and balanced decoder, question
cross-entropy, curve by question size, for "stack alone" and "stack x A" (A = S018's direction A, no B):
    dev   : stack = out-of-fold devcv prediction; frozen oof_ord_tau__<sources>.npz vs oof_..__<TAG>.npz;
            A = data/oppid/xdev/LL_dev_e2dp.npz (ek.make_draws('dev', R=200))
    calib : stack = fitted on dev only; data/oppid/stack_dev2calib.npz vs stack_dev2calib_<TAG>.npz;
            A = data/oppid/val/LL_calib_e2dp.npz (stacker.calib_draws(R=200, seed=0))
Paired difference TAG - frozen per question with the player-bootstrap SE (rank-024 s1_score.py: B=400, seed 0), the
share of questions better / worse, and the share whose decoded answer changed. Then the pre-registered pass test
(rank-028 notes section 3): stack x A paired gain on dev >= 1 paired SE AND calib paired gain > 0.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import evalkit as ek  # noqa: E402
import stacker  # noqa: E402

TAG = sys.argv[1]
R = 8
CFG = 'ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8'
OPP = os.path.join(ek.DATA, 'oppid')
SETS = {
    'dev': dict(draws=lambda: ek.make_draws('dev', R=200), key='oof',
                frozen=os.path.join(stacker.STACK, 'oof_%s.npz' % CFG),
                new=os.path.join(stacker.STACK, 'oof_%s__%s.npz' % (CFG, TAG)),
                A=os.path.join(OPP, 'xdev', 'LL_dev_e2dp.npz')),
    'calib': dict(draws=lambda: stacker.calib_draws(R=200, seed=0), key='logp',
                  frozen=os.path.join(OPP, 'stack_dev2calib.npz'),
                  new=os.path.join(OPP, 'stack_dev2calib_%s.npz' % TAG),
                  A=os.path.join(OPP, 'val', 'LL_calib_e2dp.npz')),
}


def norm(lp):
    return lp - np.logaddexp.reduce(lp, -1, keepdims=True)


def score_set(name, cfg):
    d = cfg['draws']()
    lab, n, pidq = d['label'][:R], d['n'][:R], d['pid'][:R]
    players = np.unique(pidq)

    def per_q(lp, dec):                                       # as s1_score.py
        return np.stack([ek.per_question_score(dec(lp[r]), lab[r]) for r in range(R)])           # [R, Q]

    def boot(x, B=400, seed=0):                               # as s1_score.py: SE of the mean, players resampled
        rng = np.random.default_rng(seed)
        pi = np.searchsorted(players, pidq)
        s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
        c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
        ix = rng.integers(0, len(players), (B, len(players)))
        return float((s[ix].sum(1) / c[ix].sum(1)).std())

    def ce(lp):
        return float(-np.take_along_axis(norm(lp), lab[..., None], -1).mean())

    def line(label, lp):
        e, b = per_q(lp, ek.decode_expscore), per_q(lp, ek.decode_balanced)
        cur = ' / '.join('%.3f' % e[n == k].mean() for k in (5, 10, 15, 20))
        print('  %-24s expscore %.4f +- %.4f | balanced %.4f | CE %.4f | n=5/10/15/20: %s' % (
            label, e.mean(), boot(e), b.mean(), ce(lp), cur), flush=True)
        return e

    A = np.load(cfg['A'])['LLa'][:R]
    st = {k: np.load(cfg[k])[cfg['key']] for k in ('frozen', 'new')}
    assert st['frozen'].shape == st['new'].shape and st['frozen'].shape[1:] == A.shape[1:], (st['frozen'].shape, A.shape)
    st = {k: norm(v[:R]) for k, v in st.items()}
    print('SET %s, draws 0-%d, %d questions per draw, %d players' % (name, R - 1, lab.shape[1], len(players)))
    print('  frozen %s | %s %s | A %s' % (os.path.basename(cfg['frozen']), TAG, os.path.basename(cfg['new']),
                                         os.path.relpath(cfg['A'], ek.ROOT)))
    out = {}
    for what, add in (('stack alone', np.zeros_like(A)), ('stack x A', A)):
        ef = line('frozen  ' + what, st['frozen'] + add)
        en = line('%-7s ' % TAG + what, st['new'] + add)
        dlt = en - ef
        se = boot(dlt)
        chg = np.stack([ek.decode_expscore(st['new'][r] + add[r]) != ek.decode_expscore(st['frozen'][r] + add[r])
                        for r in range(R)])
        print('  paired %s - frozen (%s): %+.4f +- %.4f (player bootstrap); better on %.3f, worse on %.3f of questions; '
              'answer changed on %.3f; CE %+.4f' % (TAG, what, dlt.mean(), se, (dlt > 0).mean(), (dlt < 0).mean(),
                                                   chg.mean(), ce(st['new'] + add) - ce(st['frozen'] + add)), flush=True)
        out[what] = (float(dlt.mean()), se, float(ef.mean()), float(en.mean()))
    return out


res = {k: score_set(k, v) for k, v in SETS.items()}
gd, sd = res['dev']['stack x A'][:2]
gc = res['calib']['stack x A'][0]
ok = gd >= sd and gc > 0
print('PASS TEST (pre-registered): stack x A paired gain on dev %+.4f >= 1 paired SE %.4f: %s; calib paired gain %+.4f > 0: %s'
      ' -> %s' % (gd, sd, gd >= sd, gc, gc > 0, 'PASS' if ok else 'FAIL (S018 stays)'))
fz = [res[s][w][2] for s in ('dev', 'calib') for w in ('stack alone', 'stack x A')]
print('frozen reference (must be dev 0.6774 / 0.7754, calib 0.6749 / 0.7733): dev %.4f / %.4f, calib %.4f / %.4f -> %s' % (
    tuple(fz) + ('MATCH' if [round(x, 4) for x in fz] == [0.6774, 0.7754, 0.6749, 0.7733] else 'MISMATCH',)))
