"""rank-027: colour tilt of the frozen stack, fitted on dev (cross-fitted by player folds), checked on calib.
Pre-registered in notes.md. Writes candidate C6 only if the pre-registered pass rule holds.

    python -X utf8 logs/trials/rank-027-stack-colour/colour.py     (run from Task2_Project; CPU)
"""
import hashlib
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import evalkit as ek  # noqa: E402
import stacker  # noqa: E402

L = np.arange(10)
R8 = 8
rng = np.random.default_rng(0)


def norm(lp):
    lp = np.asarray(lp, np.float64)
    return lp - np.logaddexp.reduce(lp, -1, keepdims=True)


def apply(st, black, t):
    return norm(st + (t[0] + t[1] * black)[..., None] * L)


def ce(lp, lab):
    return float(-np.take_along_axis(norm(lp), lab[..., None], -1).mean())


def fit(st, black, lab):
    f = lambda t: ce(apply(st, black, t), lab)  # noqa: E731
    r = minimize(f, np.zeros(2), method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-8, maxiter=2000))
    return r.x


def score(lp, lab):
    return ek.per_question_score(ek.decode_expscore(lp), lab)


def boot(x, pid, B=400):
    pl = np.unique(pid)
    pi = np.searchsorted(pl, pid)
    s = np.bincount(pi.ravel(), weights=x.ravel(), minlength=len(pl))
    c = np.bincount(pi.ravel(), minlength=len(pl)).astype(float)
    ix = rng.integers(0, len(pl), (B, len(pl)))
    return float((s[ix].sum(1) / c[ix].sum(1)).std())


pools = ek.pools().set_index('player_id')

# ------------------------------------------------------------------ dev: fit, cross-fit
d = ek.make_draws('dev', R=200)
lab, pid = d['label'], d['pid']
st = norm(np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'])
assert st.shape[:2] == lab.shape
black = (pools.loc[pid.ravel(), 'colour'].to_numpy() == 'B').reshape(pid.shape).astype(float)
# check the colour against the games of draws 0-7
gt = ek.games_table().set_index('gid')['color']
for r in range(R8):
    g = d['gids'][d['goff'][r]:d['goff'][r + 1]]
    first = np.concatenate([[0], np.cumsum(d['n'][r])[:-1]])
    assert ((gt.loc[g].to_numpy()[first] == 'B') == (black[r] == 1)).all(), 'pool colour != question colour'
t_all = fit(st, black, lab)
print('dev, all 200 draws, all players: t0 %+.4f t1 %+.4f | CE %.4f -> %.4f' % (t_all[0], t_all[1], ce(st, lab), ce(apply(st, black, t_all), lab)))
folds = ek.player_folds('dev', 5, 0).set_index('player_id')['fold']
fq = folds.reindex(pid.ravel()).to_numpy().reshape(pid.shape)
assert not np.isnan(fq).any()
st_cf = np.empty_like(st)
for k in range(5):
    tr_m = fq != k
    t = fit(st[tr_m], black[tr_m], lab[tr_m])
    st_cf[fq == k] = apply(st[fq == k], black[fq == k], t)
    print('  fold %d: t0 %+.4f t1 %+.4f (fitted on %d questions)' % (k, t[0], t[1], tr_m.sum()))

la = np.load('data/oppid/xdev/LL_dev_e2dp.npz')['LLa'][:R8]
lab8, pid8, n8 = lab[:R8], pid[:R8], d['n'][:R8]


def report(name, base, new, A, lab_, pid_, n_):
    out = {}
    for what, b, c in (('stack alone', base, new), ('stack x A', base + A, new + A)):
        sb, sc = score(b, lab_), score(c, lab_)
        dlt = sc - sb
        out[what] = (dlt.mean(), boot(dlt, pid_), ce(b, lab_), ce(c, lab_))
        print('  %-5s %-11s expscore %.4f -> %.4f | paired %+.4f +- %.4f | CE %.4f -> %.4f | changed answers %.3f | by n new: %s' % (
            name, what, sb.mean(), sc.mean(), dlt.mean(), boot(dlt, pid_), ce(b, lab_), ce(c, lab_),
            (ek.decode_expscore(b) != ek.decode_expscore(c)).mean(), ' / '.join('%.3f' % sc[n_ == k].mean() for k in (5, 10, 15, 20))))
    return out


print('\nDev, draws 0-7, cross-fitted correction:')
rd = report('dev', st[:R8], st_cf[:R8], la, lab8, pid8, n8)
# residual by colour before / after (cross-fitted), stack alone
for nm, s_ in (('before', st[:R8]), ('after', st_cf[:R8])):
    ml = (np.exp(s_) * L).sum(-1)
    print('  residual true - stack mean level, %s: black %+.3f, white %+.3f' % (nm, (lab8 - ml)[black[:R8] == 1].mean(), (lab8 - ml)[black[:R8] == 0].mean()))

# ------------------------------------------------------------------ calib: numbers from all dev
dc = stacker.calib_draws(R=200, seed=0)
labc, pidc, nc = dc['label'][:R8], dc['pid'][:R8], dc['n'][:R8]
cp = pd.read_csv('logs/trials/rank-015-permove/calib_players.csv', dtype=str).set_index('player_id')['colour']
blackc = (cp.reindex(pidc.ravel()).to_numpy() == 'B').reshape(pidc.shape).astype(float)
stc = norm(np.load('data/oppid/stack_dev2calib.npz')['logp'][:R8])
lac = np.load('data/oppid/val/LL_calib_e2dp.npz')['LLa'][:R8]
print('\nCalib, draws 0-7, numbers fitted on all dev (black share %.3f):' % blackc.mean())
rc = report('calib', stc, apply(stc, blackc, t_all), lac, labc, pidc, nc)
for nm, s_ in (('before', stc), ('after', apply(stc, blackc, t_all))):
    ml = (np.exp(s_) * L).sum(-1)
    print('  residual true - stack mean level, %s: black %+.3f, white %+.3f' % (nm, (labc - ml)[blackc == 1].mean(), (labc - ml)[blackc == 0].mean()))

# ------------------------------------------------------------------ pass rule and candidate
ok = all(r['stack x A'][0] > 0 and r['stack x A'][3] < r['stack x A'][2] for r in (rd, rc))
print('\nPASS RULE (stack x A paired > 0 and CE lower, on dev cross-fitted AND calib): %s' % ('PASS' if ok else 'FAIL'))
if ok:
    ts = np.load('data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz')
    qid = ts['qid']
    za = np.load('data/oppid/all/LL_test_e2dp.npz')
    lat = za['LLa'][pd.Index(za['qid']).get_indexer(qid)]
    te = pd.read_csv('data/test_games.csv').groupby('question_id')['color'].first().reindex(qid)
    bt = (te.to_numpy() == 'B').astype(float)
    stt = norm(ts['stack'])
    a0 = ek.decode_expscore(stt + lat)
    s018 = pd.read_csv('logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv').set_index('question_id')['pred_rank']
    lev = {l: i for i, l in enumerate(ek.LEVELS)}
    assert (a0 == s018.reindex(qid).map(lev).to_numpy()).all(), 'S018 not reproduced'
    a1 = ek.decode_expscore(apply(stt, bt, t_all) + lat)
    pub = np.char.startswith(qid.astype(str), 'pub')
    ch = a1 != a0
    print('C6 vs S018: %d answers differ (public %d, private %d; by more than one level %d); black questions changed %d, white %d' % (
        ch.sum(), (ch & pub).sum(), (ch & ~pub).sum(), (np.abs(a1 - a0) > 1).sum(), (ch & (bt == 1)).sum(), (ch & (bt == 0)).sum()))
    sample = pd.read_csv(os.path.join('tutorial', 'tests', 'sample_submission_rank.csv'))
    out = pd.DataFrame({'question_id': qid, 'pred_rank': np.array(ek.LEVELS)[a1]}).set_index('question_id').reindex(sample['question_id']).reset_index()
    assert len(out) == 800 and out['pred_rank'].notna().all()
    os.makedirs(os.path.join(HERE, 'candidates'), exist_ok=True)
    path = os.path.join(HERE, 'candidates', 'candidate_20261116_e2dp_A_colour.csv')
    out.to_csv(path, index=False, lineterminator='\n')
    print('wrote', path, '| sha256', hashlib.sha256(open(path, 'rb').read()).hexdigest()[:16])
    print('answers per level (D..6D):', out['pred_rank'].value_counts().reindex(ek.LEVELS).fillna(0).astype(int).tolist())
