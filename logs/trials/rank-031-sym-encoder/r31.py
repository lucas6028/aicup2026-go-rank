"""rank-031: setup C6 (rank-030) with direction A taken from another fit tag. Same rules, same code (imports r30).

    python -X utf8 logs/trials/rank-031-sym-encoder/r31.py <tag> dev | calib | test [name]
    HOLDOUT_FINAL=1 python -X utf8 logs/trials/rank-031-sym-encoder/r31.py <tag> holdout          (once per setup; pre-registered)

<tag> names the direction-A files  data/oppid/{xdev/LL_dev,val/LL_calib,xho/LL_holdout,all/LL_test}_<tag>.npz;
'<tag1>+<tag2>' averages the evidence of two fits (the ensemble form of notes.md section 7).
Everything else is C6: z = ws * stack + wa * LLa with (ws, wa) by cross-entropy on the OTHER labelled set(s)
(dev read: calib; calib: dev; holdout and test: calib + dev), the label-free level-mix prior rule, expected-score
decoding. Each line is also given for the reference tag e2dp (S019's direction A) with its own refitted weights, and
the paired difference between the two setups (player bootstrap, draws 0-7).
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'logs', 'trials', 'rank-030-prior-shift'))
import evalkit as ek  # noqa: E402
import oppid  # noqa: E402
import stacker  # noqa: E402
import r30  # noqa: E402

REF = os.environ.get('R31_REF', 'e2dp')      # the setup every line is paired to (default: S019's direction A)
S019 = os.path.join(ROOT, 'logs', 'submissions', '2026-11-19_0808_rank_c6-weights-prior.csv')
CFG = {'dev': 'xdev', 'calib': 'val', 'holdout': 'xho', 'test': 'all'}


def load(name, tag):
    """tag 'x' = direction A of fit x; 'x+y' = the MEAN of the evidence of fits x and y (same questions, same draws)."""
    d = r30.load(name)                                   # stack, draws, labels; and e2dp's A (replaced below)
    acc = 0.0
    for t in tag.split('+'):
        z = np.load(os.path.join(oppid.DATA, 'oppid', CFG[name], 'LL_%s_%s.npz' % (name, t)))
        if name == 'test':
            ix = pd.Index(z['qid']).get_indexer(d['qid'])
            assert (ix >= 0).all() and len(set(ix)) == 800
            a = z['LLa'][ix]
        else:
            a = z['LLa'][:r30.R8]
        assert a.shape == d['s'].shape, (t, a.shape, d['s'].shape)
        acc = acc + a
    d['a'] = acc / len(tag.split('+'))
    return d


def setup(name, tag):
    """(scored set, weights, confusion, V1) under the C6 rules for `name`."""
    fit_sets, ex = {'dev': (['calib'], 'dev'), 'calib': (['dev'], 'calib'), 'holdout': (['calib', 'dev'], 'holdout'),
                    'test': (['calib', 'dev'], None)}[name]
    F = [load(s, tag) for s in fit_sets]
    w = r30.fit_weights(F)
    return load(name, tag), w, r30.confusion(F, w), r30.v1_table(ex), fit_sets


def scores(d, w, C, V1):
    zw = d['s'] * w[0] + d['a'] * w[1]
    lams = [r30.lam_hat(zw[r], d['n'][r], C, V1) for r in range(r30.R8)]
    ans = np.stack([r30.answer(zw[r], d['n'][r], V1, lams[r]) for r in range(r30.R8)])
    return r30.per_q(ans, d['lab']), lams, r30.ce(zw, d['lab'])


def main():
    tag, cmd = sys.argv[1], sys.argv[2]
    fh = open(os.path.join(HERE, 'r31_%s_%s%s.txt' % (tag, cmd, '' if REF == 'e2dp' else '_vs_' + REF)), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()
    if cmd in ('dev', 'calib', 'holdout'):
        out = {}
        for t in (REF, tag):
            d, w, C, V1, fit_sets = setup(cmd, t)
            e, lams, cee = scores(d, w, C, V1)
            out[t] = e
            log('SET %s | A = %-8s | weights (stack, A) from %s = (%.3f, %.3f) | C6 score %.4f +- %.4f | CE %.4f | n=5/10/15/20: %s | lam per draw %s' % (
                cmd, t, ' + '.join(fit_sets), w[0], w[1], e.mean(), r30.boot(e, d['pid']), cee,
                ' / '.join('%.3f' % e[d['n'] == k].mean() for k in r30.SZ), lams))
        dl = out[tag] - out[REF]
        log('paired %s - %s: %+.4f +- %.4f (better on %.3f of questions, worse on %.3f)' % (tag, REF, dl.mean(), r30.boot(dl, d['pid']), (dl > 0).mean(), (dl < 0).mean()))
    elif cmd == 'test':
        name = sys.argv[3] if len(sys.argv) > 3 else 'r31_%s' % tag
        d, w, C, V1, _ = setup('test', tag)
        zw = d['s'] * w[0] + d['a'] * w[1]
        prof = r30.lam_profile(zw, d['n'], C, V1)
        lam = r30.lam_hat(zw, d['n'], C, V1)
        pub = np.array([q.startswith('pub') for q in d['qid']])
        log('TEST (label-free) | A = %s | weights (%.4f, %.4f) | lambda-hat %.2f | log-likelihood minus lam=0 over %s: %s' % (
            tag, w[0], w[1], lam, r30.LAMS.tolist(), np.round(prof, 2).tolist()))
        for tg_, m in (('public half', pub), ('private half', ~pub)):
            p2 = r30.lam_profile(zw[m], d['n'][m], C, V1)
            log('   %s alone: lambda-hat %.2f, profile %s' % (tg_, r30.LAMS[p2.argmax()], np.round(p2, 2).tolist()))
        sample = pd.read_csv(os.path.join(ROOT, 'tutorial', 'tests', 'sample_submission_rank.csv'))
        old = pd.read_csv(S019).set_index('question_id')['pred_rank'].reindex(d['qid']).to_numpy()
        lev = {l: i for i, l in enumerate(ek.LEVELS)}
        os.makedirs(os.path.join(HERE, 'candidates'), exist_ok=True)
        for nm, ans in ((name, r30.answer(zw, d['n'], V1, lam)), (name + '_noprior', ek.decode_expscore(zw))):
            pr = np.array(ek.LEVELS)[ans]
            out = pd.DataFrame({'question_id': d['qid'], 'pred_rank': pr}).set_index('question_id').reindex(sample['question_id']).reset_index()
            assert len(out) == 800 and out['pred_rank'].notna().all() and (out['question_id'] == sample['question_id']).all()
            path = os.path.join(HERE, 'candidates', 'candidate_%s.csv' % nm)
            out.to_csv(path, index=False, lineterminator='\n')
            dl = np.abs(np.array([lev[x] for x in pr]) - np.array([lev[x] for x in old]))
            log('   wrote %s | sha256 %s' % (os.path.relpath(path, ROOT), hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]))
            log('      answers per level D..6D %s | differs from S019 on %d public / %d private questions (%d by more than one level) | by size %s' % (
                np.bincount(ans, minlength=10).tolist(), (dl[pub] > 0).sum(), (dl[~pub] > 0).sum(), (dl > 1).sum(), [int((dl[d['n'] == k] > 0).sum()) for k in r30.SZ]))
    else:
        raise SystemExit('unknown command ' + cmd)


if __name__ == '__main__':
    main()
