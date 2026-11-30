"""rank-032: setup C6 (rank-030) with another STACK (a variant of spec.py) and a chosen direction-A form.

    python -X utf8 logs/trials/rank-032-stack-v2/r32.py <variant> <A form> dev | calib | test [name]
    HOLDOUT_FINAL=1 python -X utf8 logs/trials/rank-032-stack-v2/r32.py <variant> <A form> holdout     (once per setup)

<variant>: v2a ... (spec.py), or `frozen` for the frozen L1 stack.   <A form>: e2dp, or e2dp+r31s2 (rank-031 r31.py).
Stack files of a variant: dev = its out-of-fold devcv prediction, calib = fitted on dev only (dev2calib), holdout and
test = its final model (fitted on dev + calib). Everything else is C6 unchanged, through rank-030 / rank-031 code:
z = ws * stack + wa * A with (ws, wa) from the OTHER labelled set(s), the label-free level-mix rule, expected-score
decoding. Every labelled command prints three setups and their paired differences (player bootstrap, draws 0-7):
    frozen stack x e2dp (= S019's setup)   |   frozen stack x <A form>   |   <variant> x <A form>
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'logs', 'trials', 'rank-031-sym-encoder'))
sys.path.insert(0, os.path.join(ROOT, 'logs', 'trials', 'rank-030-prior-shift'))
import r30  # noqa: E402
import r31  # noqa: E402
import spec  # noqa: E402

ek, oppid, stacker = r31.ek, r31.oppid, r31.stacker
S019 = r31.S019


def stack_of(name, v, d):
    """Stack log-probs of variant v for the set (aligned like d['s'])."""
    if v == 'frozen':
        return d['s']
    if name == 'dev':
        s = np.load(os.path.join(stacker.STACK, 'oof_%s__%s.npz' % (spec.cfg(v), v)))['oof'][:r30.R8]
    elif name == 'calib':
        s = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_dev2calib_%s.npz' % v))['logp'][:r30.R8]
    elif name == 'holdout':
        s = np.load(os.path.join(oppid.DATA, 'oppid', 'stack_holdout_%s.npz' % v))['logp'][:r30.R8]
    else:
        z = np.load(os.path.join(stacker.STACK, 'test_qlogp_%s.npz' % v))
        ix = pd.Index(z['qid'].astype(str)).get_indexer(d['qid'])
        assert (ix >= 0).all() and len(set(ix)) == 800
        s = z['logp'][ix]
    s = r30.lsm(np.asarray(s, np.float64))
    assert s.shape == d['s'].shape, (s.shape, d['s'].shape)
    return s


def load(name, v, form):
    d = r31.load(name, form)
    d['s'] = stack_of(name, v, d)
    return d


def setup(name, v, form):
    fit_sets, ex = {'dev': (['calib'], 'dev'), 'calib': (['dev'], 'calib'), 'holdout': (['calib', 'dev'], 'holdout'),
                    'test': (['calib', 'dev'], None)}[name]
    F = [load(s, v, form) for s in fit_sets]
    w = r30.fit_weights(F)
    return load(name, v, form), w, r30.confusion(F, w), r30.v1_table(ex), fit_sets


def main():
    v, form, cmd = sys.argv[1], sys.argv[2], sys.argv[3]
    fh = open(os.path.join(HERE, 'r32_%s_%s_%s.txt' % (v, form, cmd)), 'w', encoding='utf-8')

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + '\n')
        fh.flush()
    if cmd in ('dev', 'calib', 'holdout'):
        out = {}
        setups = [('frozen', 'e2dp')]
        for s in (('frozen', form), (v, form)):
            if s not in setups:
                setups.append(s)
        for sv, sf in setups:
            d, w, C, V1, fit_sets = setup(cmd, sv, sf)
            e, lams, cee = r31.scores(d, w, C, V1)
            alone = r30.per_q(np.stack([ek.decode_expscore(d['s'][r]) for r in range(r30.R8)]), d['lab'])
            out[(sv, sf)] = e
            log('SET %s | stack %-6s x A %-11s | weights (stack, A) from %s = (%.3f, %.3f) | C6 score %.4f +- %.4f | CE %.4f | n=5/10/15/20: %s | stack alone %.4f | lam %s' % (
                cmd, sv, sf, ' + '.join(fit_sets), w[0], w[1], e.mean(), r30.boot(e, d['pid']), cee,
                ' / '.join('%.3f' % e[d['n'] == k].mean() for k in r30.SZ), alone.mean(), sorted(set(lams))))
        ref = out[setups[0]]
        for s in setups[1:]:
            dl = out[s] - ref
            log('paired (%s x %s) - (frozen x e2dp): %+.4f +- %.4f (better on %.3f of questions, worse on %.3f)' % (
                s[0], s[1], dl.mean(), r30.boot(dl, d['pid']), (dl > 0).mean(), (dl < 0).mean()))
        if len(setups) == 3:
            dl = out[setups[2]] - out[setups[1]]
            log('paired (%s x %s) - (frozen x %s) [the stack step alone]: %+.4f +- %.4f' % (v, form, form, dl.mean(), r30.boot(dl, d['pid'])))
    elif cmd == 'test':
        name = sys.argv[4] if len(sys.argv) > 4 else 'r32_%s_%s' % (v, form.replace('+', '_'))
        d, w, C, V1, _ = setup('test', v, form)
        zw = d['s'] * w[0] + d['a'] * w[1]
        prof = r30.lam_profile(zw, d['n'], C, V1)
        lam = r30.lam_hat(zw, d['n'], C, V1)
        pub = np.array([q.startswith('pub') for q in d['qid']])
        log('TEST (label-free) | stack %s x A %s | weights (%.4f, %.4f) | lambda-hat %.2f | log-likelihood minus lam=0 over %s: %s' % (
            v, form, w[0], w[1], lam, r30.LAMS.tolist(), np.round(prof, 2).tolist()))
        for tg_, m in (('public half', pub), ('private half', ~pub)):
            p2 = r30.lam_profile(zw[m], d['n'][m], C, V1)
            log('   %s alone: lambda-hat %.2f, profile %s' % (tg_, r30.LAMS[p2.argmax()], np.round(p2, 2).tolist()))
        sample = pd.read_csv(os.path.join(ROOT, 'tutorial', 'tests', 'sample_submission_rank.csv'))
        old = pd.read_csv(S019).set_index('question_id')['pred_rank'].reindex(d['qid']).to_numpy()
        lev = {l: i for i, l in enumerate(ek.LEVELS)}
        os.makedirs(os.path.join(HERE, 'candidates'), exist_ok=True)
        for nm, ans in ((name, r30.answer(zw, d['n'], V1, lam)), (name + '_noprior', ek.decode_expscore(zw))):
            pr = np.array(ek.LEVELS)[ans]
            o = pd.DataFrame({'question_id': d['qid'], 'pred_rank': pr}).set_index('question_id').reindex(sample['question_id']).reset_index()
            assert len(o) == 800 and o['pred_rank'].notna().all() and (o['question_id'] == sample['question_id']).all()
            path = os.path.join(HERE, 'candidates', 'candidate_%s.csv' % nm)
            o.to_csv(path, index=False, lineterminator='\n')
            dl = np.abs(np.array([lev[x] for x in pr]) - np.array([lev[x] for x in old]))
            log('   wrote %s | sha256 %s' % (os.path.relpath(path, ROOT), hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16]))
            log('      answers per level D..6D %s | differs from S019 on %d public / %d private questions (%d by more than one level) | by size %s' % (
                np.bincount(ans, minlength=10).tolist(), (dl[pub] > 0).sum(), (dl[~pub] > 0).sum(), (dl > 1).sum(), [int((dl[d['n'] == k] > 0).sum()) for k in r30.SZ]))
    else:
        raise SystemExit('unknown command ' + cmd)


if __name__ == '__main__':
    main()
