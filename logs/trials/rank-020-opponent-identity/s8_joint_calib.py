"""Step 8 (exploration on CALIB only): how should the match softmax be set so that identity evidence ADDS to the stack?

s5 chose (a, c0) by the level log-likelihood of one game alone. With a weak matcher that rewards spreading the
match probability over "style neighbours", whose levels track the target's apparent strength: the same thing
the stack already measures (stack x A gave no gain at gamma 1, epoch-1 encoder). Evidence that is new to the
stack is the part that comes from actually recognising the opponent, so here the criterion is the cross-entropy
of (stack + LL_A) on calib, as a function of (a, c0). rho is re-estimated for each setting on gallery games.

    s8_joint_calib.py <prefix>          e.g. nnw_ep1_sim
"""
import sys, os, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.argv = [sys.argv[0], 'none', sys.argv[1]] + sys.argv[2:]
exec(open(os.path.join(HERE, 's5_evidence.py'), encoding='utf8').read().split("labB = load(")[0])   # helpers only
labB = load(f'{PREFIX}_lab_poolB.npz'); rowsB = labB['rows']
labc = load(f'{PREFIX}_lab_calib.npz')
qc = load(f'{PREFIX}_q_calib.npz')
dc = draws_of('calib')
stc = np.load(os.path.join(OUT, 'stack_dev2calib.npz'))['logp'][:20]
cidx = np.full(len(g), -1); cidx[labc['rows']] = np.arange(len(labc['rows']))
lab = dc['label']
rng = np.random.default_rng(5)
sel = rng.choice(len(rowsB), 100000, replace=False)
fi, fv, tF, cF = labB['idx'][sel], labB['val'][sel], y[rowsB[sel]], cond[rowsB[sel]]


def ce_score(ql):
    ql = ql - np.logaddexp.reduce(ql, 2, keepdims=True)
    ce = -np.take_along_axis(ql, lab[:, :, None], 2).mean()
    pred = ql.argmax(2)
    sc = np.where(pred == lab, 1.0, np.where(np.abs(pred - lab) == 1, 1 / np.e, 0.0)).mean()
    return ce, sc


print('stack alone: CE %.4f argmax score %.4f' % ce_score(stc))
med = float(np.median(labc['val'][:, 0])); sd = float(labc['val'][:, 0].std())
print('calib top labelled score: median %.2f sd %.2f' % (med, sd))
for a in (0.7, 1.0, 1.5, 2.0, 3.0, 5.0):
    for k in (0.0, 1.0, 2.0, 3.0, 4.0):
        c0 = a * (med + k * sd)
        p, pn, _ = lab_probs(fi, fv, a, c0)
        rho = fit_rho(p, plevel[fi], tF, cF, iters=12)
        p, pn, _ = lab_probs(labc['idx'], labc['val'], a, c0)
        gl = game_evidence_A(p, pn, plevel[labc['idx']], cond[labc['rows']], rho)
        LLa = sum_games(gl, cidx, dc)
        ce_a, sc_a = ce_score(LLa)
        ce_j, sc_j = ce_score(stc + LLa)
        print(f'a {a:4.1f} nobody at median + {k:.0f} sd (c0 {c0:6.1f}): mean p_none {pn.mean():.3f} share top p > 0.5 {(p[:, 0] > 0.5).mean():.3f} | A alone CE {ce_a:.4f} score {sc_a:.4f} | stack x A CE {ce_j:.4f} score {sc_j:.4f}', flush=True)
