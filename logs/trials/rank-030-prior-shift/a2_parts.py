"""rank-030 a2: direction A's per-game evidence split into its two parts, for refitting how the unrecognised mass counts.

    python -X utf8 logs/trials/rank-030-prior-shift/a2_parts.py <set> [<set> ...]      sets: calib dev test (holdout needs HOLDOUT_FINAL=1)

S018's evidence of one game for target level t is log(pn + S[t]) with pn = P(the opponent is nobody we know) and
S[t] = sum over candidates G of p_G * rho[c, t, level_G] * personal-profile ratio. This script recomputes pn and S with
idpipe's own functions (fit e2dp), checks that sum over a question's games of log(pn + S) equals the stored LLa, and
writes data/oppid/<cfg>/parts_<set>_e2dp.npz: pn [G], S [G, 10], cond [G], gid [G]. Label-free (no level of the
scored players is read)."""
import os
import sys

os.environ.setdefault('IDPIPE_TAG', '_e2dp')
os.environ.setdefault('IDPIPE_FIT', 'e2dp')
os.environ.setdefault('IDPIPE_RUNS', 'val:sid_val_d20,sid_val_w192;xdev:sid_xdev_d20,sid_xdev_w192;xho:sid_xho_d20,sid_xho_w192;all:sid_all_d20,sid_all_w192')
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import idpipe  # noqa: E402

CFG_OF = dict(calib='val', dev='xdev', holdout='xho', test='all')

for s in sys.argv[1:]:
    if s == 'holdout':
        assert os.environ.get('HOLDOUT_FINAL') == '1', 'holdout products only for the one pre-registered read'
    X = idpipe.Ctx(CFG_OF[s])
    P, PB = idpipe._load_params()
    X.classes()
    lab = X.load('idc_lab_%s.npz' % s)
    idx, val = lab['idx'][:, :idpipe.TOPM], lab['val'][:, :idpipe.TOPM]
    X.guard_lab(dict(rows=lab['rows'], idx=idx, val=val), 'idc_lab_%s (a2)' % s, False)
    p, pn = idpipe.lab_probs(idx, val, P['a'], P['c0'])
    pp = idpipe.fit_get()['pp']
    Npp, pi0, nconf = idpipe.pp_tables(X, PB, pp['thr'])
    if s == 'test':
        tg = X.tg
        c = np.where(tg['hd'].to_numpy() == 0, 0, np.where((tg['color'] == 'B').to_numpy(), 1, 2))[lab['rows'] - X.N]
    else:
        c = X.cond[lab['rows']]
    full = idpipe.game_evidence_pp(p, pn, idx, X.plevel, c, P['rho'], Npp, pi0, pp['kappa'])     # log(pn + S)
    S = np.exp(full) - pn[:, None]
    assert (S > -1e-12).all()
    S = np.maximum(S, 0.0)
    # check against the stored LLa
    st = np.load(X.path('LL_%s.npz' % s))
    if s == 'test':
        import pandas as pd
        qid = st['qid']
        qpos = pd.Series(np.arange(len(qid)), index=qid)
        LLa = np.zeros((len(qid), 10))
        np.add.at(LLa, qpos[X.tg['question_id'].to_numpy()[lab['rows'] - X.N]].to_numpy(), full)
        err = np.abs(LLa - st['LLa']).max()
        qidx = qpos[X.tg['question_id'].to_numpy()[lab['rows'] - X.N]].to_numpy()
        np.savez(os.path.join(X.dir, 'parts_test_e2dp.npz'), pn=pn, S=S, cond=c, gid=lab['rows'], q=qidx, qid=qid)
    else:
        d = X.draws(s, 8)
        gidx = np.full(X.N, -1)
        gidx[lab['rows']] = np.arange(len(lab['rows']))
        pos = gidx[d['gids']]
        assert (pos >= 0).all()
        LLa = np.empty((8, d['n'].shape[1], 10))
        for r in range(8):
            g0, g1 = d['goff'][r], d['goff'][r + 1]
            LLa[r] = np.add.reduceat(full[pos[g0:g1]], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
        err = np.abs(LLa - st['LLa'][:8]).max()
        np.savez(os.path.join(X.dir, 'parts_%s_e2dp.npz' % s), pn=pn, S=S, cond=c, gid=lab['rows'])
    print('%s (config %s): %d games | mean pn %.3f | max |recomputed LLa - stored LLa| = %.2e' % (s, X.name, len(pn), pn.mean(), err), flush=True)
    assert err < 1e-6, 'the parts do not reproduce the stored evidence'
