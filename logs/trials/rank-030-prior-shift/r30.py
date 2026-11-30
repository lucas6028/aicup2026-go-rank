"""rank-030: (1) one weight for the stack and one for direction A, (2) a label-free level-mix prior per question size.

    python -X utf8 logs/trials/rank-030-prior-shift/r30.py fit | dev | calib | sim | test
    HOLDOUT_FINAL=1 python -X utf8 logs/trials/rank-030-prior-shift/r30.py holdout      (once; pre-registered in notes.md)

Inputs (all existing S018 products; nothing is re-trained):
    stack log-probs   dev: stage-F out-of-fold | calib: stack fitted on dev only | holdout / test: the frozen L1 stack
    direction A (LLa) fit e2dp: xdev (dev), val (calib), xho (holdout), all (test)

Setup "C6":
  z = ws * stack + wa * LLa                 (ws, wa): cross-entropy on labelled draws 0-7, 2 numbers
  prior per question size n:  pi_n(L) proportional to V1_n(L) ** lam
      V1_n(L) = number of labelled TRAINING players of level L that own >= n HD<=1 games of one colour
                (the players that could have supplied a question of that size); the scored part is left out
      lam     = the value on the grid 0, 0.25, ..., 2 that maximises the multinomial likelihood of the question set's
                own uniform-prior answers, given the confusion matrix P(answer | level, n) of the labelled draws;
                kept only if it beats lam = 0 by LRT = 1.92 nats (likelihood-ratio test at 5%), else lam = 0.
                LABEL-FREE for the question set that is being answered. lam = 0 is the old pipeline (uniform prior).
  answer = expected-score decoding of z + log pi_n.

What is fitted where:
    dev read       ws, wa and the confusion matrix from calib; V1 without the dev players
    calib mirror   ws, wa and the confusion matrix from dev;   V1 without the calib players
    holdout, test  ws, wa and the confusion matrix from calib + dev; V1 without the holdout players (holdout) / all players (test)
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402
import stacker  # noqa: E402

R8 = 8
SZ = (5, 10, 15, 20)
LAMS = np.round(np.arange(0, 2.01, 0.25), 2)
LRT = 1.92          # half the 95% point of chi-square(1): one free number (lam) against the uniform prior
DATA = oppid.DATA
OOF = os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz')
S018 = os.path.join(ROOT, 'logs', 'submissions', '2026-11-15_0747_rank_loo-e2dp.csv')
np.set_printoptions(linewidth=200, precision=3, suppress=True)


def lsm(x):
    return x - np.logaddexp.reduce(x, -1, keepdims=True)


def load(name):
    """dict(s, a [R, Q, 10], lab, n, pid [R, Q]); test: [800, 10] and qid."""
    if name == 'test':
        st = np.load(os.path.join(stacker.STACK, 'test_qlogp_l1_ord_tau_full_20261110.npz'))
        ll = np.load(os.path.join(DATA, 'oppid', 'all', 'LL_test_e2dp.npz'))
        qid = st['qid']
        ix = pd.Index(ll['qid']).get_indexer(qid)
        assert (ix >= 0).all() and len(set(ix)) == 800
        tg = pd.read_csv(os.path.join(DATA, 'test_games.csv'), usecols=['question_id', 'num_games']).drop_duplicates('question_id').set_index('question_id')
        return dict(qid=qid, s=lsm(st['logp'].astype(np.float64)), a=ll['LLa'][ix], n=tg['num_games'].reindex(qid).to_numpy())
    if name == 'dev':
        d = ek.make_draws('dev', R=200)
        s = np.load(OOF)['oof'][:R8]
        a = np.load(os.path.join(DATA, 'oppid', 'xdev', 'LL_dev_e2dp.npz'))['LLa'][:R8]
    elif name == 'calib':
        d = stacker.calib_draws(R=200, seed=0)
        s = np.load(os.path.join(DATA, 'oppid', 'stack_dev2calib.npz'))['logp'][:R8]
        a = np.load(os.path.join(DATA, 'oppid', 'val', 'LL_calib_e2dp.npz'))['LLa'][:R8]
    else:
        assert name == 'holdout' and os.environ.get('HOLDOUT_FINAL') == '1', 'holdout is single-use: set HOLDOUT_FINAL=1 for the one pre-registered read'
        d = ek.make_draws('holdout', R=200)
        s = np.load(os.path.join(DATA, 'oppid', 'stack_holdout_l1.npz'))['logp'][:R8]
        a = np.load(os.path.join(DATA, 'oppid', 'xho', 'LL_holdout_e2dp.npz'))['LLa'][:R8]
    return dict(s=lsm(s.astype(np.float64)), a=a, lab=d['label'][:R8], n=d['n'][:R8], pid=d['pid'][:R8])


def ce(lp, lab):
    return float(-np.take_along_axis(lsm(lp), lab[..., None], -1).mean())


def fit_weights(sets):
    """(ws, wa) minimising the mean question cross-entropy of ws * stack + wa * LLa over the given labelled sets."""
    r = minimize(lambda p: np.mean([ce(d['s'] * p[0] + d['a'] * p[1], d['lab']) for d in sets]), [1.0, 1.0], method='L-BFGS-B')
    return float(r.x[0]), float(r.x[1])


def v1_table(exclude=None):
    """{n: [10]} share of each level among labelled training players with >= n HD<=1 games of one colour.
    exclude: a part of oppid.split_players() ('dev', 'holdout', 'calib') whose players are left out."""
    g, _ = oppid.load_train()
    part = g['player_id'].map(oppid.split_players())
    g = g[(g['hd'] <= 1) & (part != exclude)] if exclude else g[g['hd'] <= 1]
    c = g.groupby(['player_id', 'color']).size().unstack(fill_value=0)
    lev = g.groupby('player_id')['y'].first().reindex(c.index).to_numpy()
    mx = c.max(axis=1).to_numpy()
    out = {}
    for k in SZ:
        cnt = np.bincount(lev[mx >= k], minlength=10).astype(float)
        out[k] = cnt / cnt.sum()
    return out


def prior(V1, lam, k):
    p = V1[k] ** lam
    return p / p.sum()


def confusion(sets, w):
    """{n: C[answer, level]} = P(uniform-prior answer | level) at question size n, add-0.25 smoothing."""
    out = {}
    for k in SZ:
        C = np.full((10, 10), 0.25)
        for d in sets:
            an = ek.decode_expscore(d['s'] * w[0] + d['a'] * w[1])
            m = d['n'] == k
            np.add.at(C, (an[m], d['lab'][m]), 1)
        out[k] = C / C.sum(0, keepdims=True)
    return out


def lam_profile(z, n, C, V1):
    """log-likelihood of the question set's uniform-prior answers for every lam of the grid, minus the one at lam = 0."""
    an = ek.decode_expscore(z)
    ll = np.array([sum(float(np.bincount(an[n == k], minlength=10) @ np.log(C[k] @ prior(V1, lam, k))) for k in SZ) for lam in LAMS])
    return ll - ll[0]


def lam_hat(z, n, C, V1):
    """Likelihood-ratio rule: the best lam of the grid if it beats lam = 0 by LRT nats, else 0 (uniform prior)."""
    prof = lam_profile(z, n, C, V1)
    return float(LAMS[prof.argmax()]) if prof.max() >= LRT else 0.0


def answer(z, n, V1, lam):
    adj = np.zeros_like(z)
    for k in SZ:
        adj[n == k] = np.log(prior(V1, lam, k) * 10.0)
    return ek.decode_expscore(z + adj)


def boot(x, pid, B=400, seed=0):
    players = np.unique(pid)
    rng = np.random.default_rng(seed)
    pi = np.searchsorted(players, pid)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(players))
    c = np.bincount(pi.ravel(), minlength=len(players)).astype(float)
    ix = rng.integers(0, len(players), (B, len(players)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


def per_q(ans, lab):
    return np.stack([ek.per_question_score(ans[r], lab[r]) for r in range(len(lab))])


def read(name, d, w, C, V1, log):
    """Scores of one labelled set: S018 (weights 1, 1), weights only, weights + the label-free prior rule."""
    z1 = d['s'] + d['a']
    zw = d['s'] * w[0] + d['a'] * w[1]
    lams = [lam_hat(zw[r], d['n'][r], C, V1) for r in range(R8)]
    e0 = per_q(ek.decode_expscore(z1), d['lab'])
    ew = per_q(ek.decode_expscore(zw), d['lab'])
    er = per_q(np.stack([answer(zw[r], d['n'][r], V1, lams[r]) for r in range(R8)]), d['lab'])
    e1 = per_q(np.stack([answer(zw[r], d['n'][r], V1, 1.0) for r in range(R8)]), d['lab'])

    def line(tag, e, ref=None):
        cur = ' / '.join('%.3f' % e[d['n'] == k].mean() for k in SZ)
        t = '  %-34s %.4f +- %.4f | n=5/10/15/20: %s' % (tag, e.mean(), boot(e, d['pid']), cur)
        if ref is not None:
            t += ' | paired to S018 setup %+.4f +- %.4f' % ((e - ref).mean(), boot(e - ref, d['pid']))
        log(t)
    log('SET %s, draws 0-%d, %d questions per draw | weights (stack, A) = (%.3f, %.3f) | CE: S018 %.4f, weighted %.4f' % (
        name, R8 - 1, d['lab'].shape[1], w[0], w[1], ce(z1, d['lab']), ce(zw, d['lab'])))
    line('S018 setup (weights 1, 1)', e0)
    line('weights only', ew, e0)
    line('C6 = weights + prior rule', er, e0)
    line('(not the setup) weights + lam = 1', e1, e0)
    log('  lambda-hat per draw (label-free): %s' % lams)
    return er.mean()


def cmd_fit(log):
    D = {s: load(s) for s in ('calib', 'dev')}
    out = {}
    for tag, sets in (('calib', ['calib']), ('dev', ['dev']), ('calib+dev', ['calib', 'dev'])):
        w = fit_weights([D[s] for s in sets])
        out[tag] = w
        log('weights fitted on %-9s (stack, A) = (%.4f, %.4f) | CE there %.4f (weights 1, 1: %.4f)' % (
            tag, w[0], w[1], np.mean([ce(D[s]['s'] * w[0] + D[s]['a'] * w[1], D[s]['lab']) for s in sets]),
            np.mean([ce(D[s]['s'] + D[s]['a'], D[s]['lab']) for s in sets])))
    json.dump(out, open(os.path.join(HERE, 'r30_weights.json'), 'w'), indent=1)
    for ex in (None, 'dev', 'holdout', 'calib'):
        V = v1_table(ex)
        log('V1 (players left out: %s), questions per 200 by level D..6D:' % ex)
        for k in SZ:
            log('   n=%2d %s kyu share %.3f' % (k, np.round(V[k] * 200, 1), V[k][:4].sum()))


def cmd_labelled(name, log):
    if name == 'dev':
        fit_sets, ex = ['calib'], 'dev'
    elif name == 'calib':
        fit_sets, ex = ['dev'], 'calib'
    else:
        fit_sets, ex = ['calib', 'dev'], 'holdout'
    F = [load(s) for s in fit_sets]
    w = fit_weights(F)
    C = confusion(F, w)
    V1 = v1_table(ex)
    log('weights and confusion matrix from %s; V1 without the %s players' % (' + '.join(fit_sets), ex))
    read(name, load(name), w, C, V1, log)


def cmd_test(log):
    F = [load('calib'), load('dev')]
    w = fit_weights(F)
    C = confusion(F, w)
    V1 = v1_table(None)
    t = load('test')
    zw = t['s'] * w[0] + t['a'] * w[1]
    prof = lam_profile(zw, t['n'], C, V1)
    lam = lam_hat(zw, t['n'], C, V1)
    pub = np.array([q.startswith('pub') for q in t['qid']])
    log('TEST (label-free): weights (%.4f, %.4f) | lambda-hat %.2f | log-likelihood minus lam=0 over the grid %s: %s' % (
        w[0], w[1], lam, LAMS.tolist(), np.round(prof, 2).tolist()))
    for tag, m in (('public half', pub), ('private half', ~pub)):
        p2 = lam_profile(zw[m], t['n'][m], C, V1)
        log('   %s alone: lambda-hat %.2f, profile %s' % (tag, LAMS[p2.argmax()], np.round(p2, 2).tolist()))
    sample = pd.read_csv(os.path.join(ROOT, 'tutorial', 'tests', 'sample_submission_rank.csv'))
    old = pd.read_csv(S018).set_index('question_id')['pred_rank'].reindex(t['qid']).to_numpy()
    base = np.array(ek.LEVELS)[ek.decode_expscore(t['s'] + t['a'])]
    assert (base == old).all(), 'stack + A with weights 1, 1 must reproduce S018'
    log('   weights (1, 1) and no prior reproduce S018: 800 / 800')
    os.makedirs(os.path.join(HERE, 'candidates'), exist_ok=True)
    lev = {l: i for i, l in enumerate(ek.LEVELS)}
    for name, ans in (('20261119_c6_weights_prior', answer(zw, t['n'], V1, lam)), ('20261119_c6w_weights_only', ek.decode_expscore(zw))):
        pr = np.array(ek.LEVELS)[ans]
        out = pd.DataFrame({'question_id': t['qid'], 'pred_rank': pr}).set_index('question_id').reindex(sample['question_id']).reset_index()
        assert len(out) == 800 and out['pred_rank'].notna().all() and (out['question_id'] == sample['question_id']).all()
        path = os.path.join(HERE, 'candidates', 'candidate_%s.csv' % name)
        out.to_csv(path, index=False, lineterminator='\n')
        dl = np.abs(np.array([lev[x] for x in pr]) - np.array([lev[x] for x in old]))
        log('   wrote %s | sha256 %s' % (os.path.relpath(path, ROOT), hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]))
        log('      answers per level D..6D %s | differs from S018 on %d public / %d private questions (%d by more than one level)' % (
            np.bincount(ans, minlength=10).tolist(), (dl[pub] > 0).sum(), (dl[~pub] > 0).sum(), (dl > 1).sum()))
        log('      by size n=5/10/15/20: changed %s' % [int((dl[t['n'] == k] > 0).sum()) for k in SZ])


def cmd_sim(log):
    """Does the rule find the mix? 800-question sets (200 per size) re-drawn from the labelled draws with level mix V1 ** lam_true."""
    rng = np.random.default_rng(0)
    for name, other in (('dev', 'calib'), ('calib', 'dev')):
        d, F = load(name), [load(other)]
        w = fit_weights(F)
        C = confusion(F, w)
        V1 = v1_table(name)
        z = (d['s'] * w[0] + d['a'] * w[1]).reshape(-1, 10)
        lab, nn = d['lab'].ravel(), d['n'].ravel()
        for lt in (0.0, 0.5, 1.0, 1.5):
            res = []
            for _ in range(200):
                ix = []
                for k in SZ:
                    cand = np.flatnonzero(nn == k)
                    pw = prior(V1, lt, k)[lab[cand]]
                    ix.append(rng.choice(cand, 200, p=pw / pw.sum()))
                ix = np.concatenate(ix)
                l = lam_hat(z[ix], nn[ix], C, V1)
                sc = lambda a: ek.per_question_score(a, lab[ix]).mean()
                res.append((l, sc(ek.decode_expscore(z[ix])), sc(answer(z[ix], nn[ix], V1, l)), sc(answer(z[ix], nn[ix], V1, lt))))
            res = np.array(res)
            log('  sets drawn from %-5s with true lam %.1f: lambda-hat %.2f (sd %.2f) | uniform prior %.4f | rule %.4f (%+.4f) | true lam %.4f' % (
                name, lt, res[:, 0].mean(), res[:, 0].std(), res[:, 1].mean(), res[:, 2].mean(), (res[:, 2] - res[:, 1]).mean(), res[:, 3].mean()))


if __name__ == '__main__':
    cmd = sys.argv[1]
    fh = open(os.path.join(HERE, 'r30_%s.txt' % cmd), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()
    if cmd == 'fit':
        cmd_fit(log)
    elif cmd in ('dev', 'calib', 'holdout'):
        cmd_labelled(cmd, log)
    elif cmd == 'test':
        cmd_test(log)
    elif cmd == 'sim':
        cmd_sim(log)
    else:
        raise SystemExit('unknown command ' + cmd)
