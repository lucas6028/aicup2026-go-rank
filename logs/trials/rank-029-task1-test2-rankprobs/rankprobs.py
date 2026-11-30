"""rank-029: rank posteriors for the Task 1 test2 units with the FROZEN Task 2 pipelines (apply only, nothing fitted).

    python -X utf8 rankprobs.py regress      # Task 2 test through this file's code paths: must reproduce the stored
                                             # stack logp, hand features, permove logp, direction-A files, LLa, S018
    python -X utf8 rankprobs.py hand         # hand features of the new games     -> data/t1test2/stack/hand_test.npz
    python -X utf8 rankprobs.py permove      # calibrated permove members          -> data/t1test2/preds/permove*_test.npz
    python -X utf8 rankprobs.py ida          # direction A (fit e2dp, all-players gallery) -> data/t1test2/oppid/
    python -X utf8 rankprobs.py final        # both versions -> Task1_Project/results/ + summary

Version A = softmax(frozen L1 stack logp)  (data/stack/final_l1_ord_tau_full_20261110.npz)
Version B = softmax(stack logp + LLa)      (S018: direction A with sid_all_d20 + sid_all_w192, exemplar scores,
                                            personal pairing profiles kappa 30, all-players gallery, NO direction B)
Posteriors before any decoding; no per-level balance.
Unit = one candidate (its 10 games) or one question (its 1-5 games); games of both colours; each game keeps its own
target colour (the `color` column) in every source, exactly as a single-colour Task 2 question does per game.
"""
import hashlib
import json
import os
import sys
import time
import types

os.environ.setdefault('IDPIPE_TAG', '_e2dp')
os.environ.setdefault('IDPIPE_FIT', 'e2dp')
os.environ.setdefault('IDPIPE_RUNS', 'all:sid_all_d20,sid_all_w192')
assert (os.environ['IDPIPE_TAG'], os.environ['IDPIPE_FIT'], os.environ['IDPIPE_RUNS']) == (
    '_e2dp', 'e2dp', 'all:sid_all_d20,sid_all_w192'), 'S018 setup only'

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
SRC = os.path.join(ROOT, 'src')
sys.path.insert(0, SRC)
sys.path.insert(0, os.path.join(SRC, 'permove'))
DATA = os.path.join(ROOT, 'data')
NEW = os.path.join(DATA, 't1test2')
RESULTS = os.path.normpath(os.path.join(ROOT, '..', 'Task1_Project', 'results'))
MODEL = os.path.join(DATA, 'stack', 'final_l1_ord_tau_full_20261110.npz')
MODEL_SHA = 'b46107af7f8e6d984dd41222f5401c09e54431a9259f287b4a228200c34dcffd'
S018_CSV = os.path.join(ROOT, 'logs', 'trials', 'rank-024-loo-gallery-fpp', 'candidates', 'candidate_20261115_e2dp_A.csv')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
PCOLS = ['p_' + lv for lv in LEVELS]
PERMOVE = {   # member file name -> (new feature file, stored Task 2 test file whose calibration json is applied)
    'permove': ('permove/full/feat_test.npz', 'data/preds/permove/permove_test.npz'),
    'permove_pc': ('permove/pc/feat_test.npz', 'data/preds/permove/permove_pc_test.npz'),
    'permove_opp': ('permove/full_opp/feat_test.npz', 'data/preds/permove/permove_opp_test.npz'),
    'permove_pc_opp': ('permove/pc_opp/feat_test.npz', 'data/preds/permove/permove_pc_opp_test.npz'),
}
T0 = time.time()


def say(*a):
    print('[%6.0fs]' % (time.time() - T0), *a, flush=True)


def sha256(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def lsm(z):
    return z - np.logaddexp.reduce(z, axis=1, keepdims=True)


# ============================================================================ units of the new set
def new_units():
    """(units DataFrame in output order, gids flat, n per unit) of data/t1test2."""
    un = pd.read_csv(os.path.join(NEW, 'units.csv'))
    tg = pd.read_csv(os.path.join(NEW, 'test_games.csv'), usecols=['gid', 'question_id', 'k', 'color', 'hd', 'num_games'])
    grp = tg.sort_values(['question_id', 'k']).groupby('question_id', sort=False)
    gids = np.concatenate([grp.get_group(u).gid.to_numpy(np.int64) for u in un['id']])
    n = un['n_games'].to_numpy(np.int64)
    assert (grp.size().loc[un['id']].to_numpy() == n).all() and n.sum() == len(gids) == len(tg)
    return un, gids, n


# ============================================================================ stack
def new_path(template):
    """Frozen member template (e.g. data/preds/cnn_v2/cnn_v2_{split}.npz) -> its file for the new set."""
    t = template.replace('\\', '/')
    base = os.path.basename(t).format(split='test')
    if t.startswith('data/preds/'):
        return os.path.join(NEW, 'preds', base)
    if t.startswith('data/humansl/'):
        return os.path.join(NEW, 'humansl', base)
    if t.startswith('data/engine8/'):
        return os.path.join(NEW, 'engine8', base)
    raise ValueError('no new-set file for %s' % template)


def load_stack():
    import stacker as st
    st.FEATCACHE = False                         # never write data/stack/featcache
    assert sha256(MODEL) == MODEL_SHA, 'frozen stack model changed'
    return st, st.load_model(MODEL)


def point_sources_to_new_set(st, m):
    """After load_model: every source of the frozen model reads the new set's files under the split name 't1test2'."""
    import handfeat
    for s in m['sources']:
        src = st.SOURCES[s]
        if src['kind'] == 'hand':
            z = np.load(os.path.join(NEW, 'stack', 'hand_test.npz'))
            handfeat._mem['t1test2'] = {k: z[k] for k in z.files}
        elif 'members' in src:
            src['members'] = [new_path(t) for t in src['members']]
        else:
            src['files'] = new_path(src['files'])
    # hand is served from handfeat._mem (its cache path data/stack/hand_t1test2.npz is never read or written)
    rep = {s: ([os.path.relpath(os.path.join(NEW, 'stack', 'hand_test.npz'), ROOT)] if st.SOURCES[s]['kind'] == 'hand'
               else [os.path.relpath(f, ROOT) for f in st.source_files(s, 't1test2')]) for s in m['sources']}
    for s, fs in rep.items():
        for f in fs:
            assert os.path.exists(os.path.join(ROOT, f)), f
    return rep


def stack_logp(st, m, split, gids, n):
    X, names = st.features(m['sources'], split, gids, n)
    assert [names[i] for i in m['cols']] == m['names']
    return st.apply(m, X[:, m['cols']], n.astype(float)), X, names


# ============================================================================ hand features
def hand_compute(data_dir):
    import go_data
    import handfeat
    import preprocess as pp
    orig = pp.GameStore
    pp.GameStore = lambda kind: go_data.GameStore(kind, data_dir)
    try:
        g = pd.read_csv(os.path.join(data_dir, 'test_games.csv'), usecols=['gid', 'color', 'n_moves', 'start', 'hd'])
        f = handfeat.compute('test', g)
    finally:
        pp.GameStore = orig
    return g['gid'].to_numpy(np.int64), f.astype(np.float32), np.array(handfeat.NAMES)


# ============================================================================ permove calibration
def permove_apply(feat_file, ref_file):
    import calib
    cals = json.loads(str(np.load(ref_file)['calibration']))
    fz = np.load(feat_file)
    S, R, N = calib.game_parts(fz['feat'])
    outs = {v: calib.apply(cals[v], S, R, N) for v in calib.VARIANTS}
    return fz, outs, cals


# ============================================================================ direction A
class _EmbRedirect:
    """np.load of <run>/emb_test_opp.npy -> data/t1test2/sid/<run>/emb_test_opp.npy (the run folders stay untouched)."""

    def __init__(self):
        self.orig = np.load
        self.hits = {}

    def __call__(self, f, *a, **k):
        if isinstance(f, str) and os.path.basename(f) == 'emb_test_opp.npy':
            run = os.path.basename(os.path.dirname(f))
            f = os.path.join(NEW, 'sid', run, 'emb_test_opp.npy')
            self.hits[run] = f
        return self.orig(f, *a, **k)


def ida(newset, outdir):
    """Stages enc, ex, idc of config 'all' (apply only) on the test sides + the direction-A evidence per unit.
    Pool-B products and every fitted number are read from the S018 run; nothing is written outside outdir."""
    import oppid
    import idpipe
    os.makedirs(outdir, exist_ok=True)
    redirect = None
    if newset:
        tg_new = pd.read_csv(os.path.join(NEW, 'test_games.csv'), usecols=['gid', 'question_id', 'test_split', 'num_games', 'k', 'color', 'n_moves', 'start', 'hd'])
        tmv_new = np.load(os.path.join(NEW, 'test_moves.npy'), mmap_mode='r')
        oppid.load_test = lambda: (tg_new, tmv_new)
        redirect = _EmbRedirect()
        np.load = redirect
        nb_file = os.path.join(NEW, 'oppid', 'nb_test.npz')
    else:
        nb_file = os.path.join(DATA, 'oppid', 'nbF_test.npz')
    try:
        X = idpipe.Ctx('all')
        orig_dir = X.dir                                          # data/oppid/all

        def path(self, fname):
            if fname == 'nb_test.npz':
                return nb_file
            if 'poolB' in fname:                                  # S018's pool-B products (gallery side), read only
                leg = idpipe.LEGACY.get('all', {}).get(fname)
                return os.path.join(idpipe.OUT, leg) if leg else os.path.join(orig_dir, idpipe.tagged(fname))
            return os.path.join(outdir, idpipe.tagged(fname))
        X.path = types.MethodType(path, X)
        X.dir = outdir
        assert [os.path.basename(r) for r in X.runs] == ['sid_all_d20', 'sid_all_w192']
        for stage in (idpipe.stage_enc, idpipe.stage_ex, idpipe.stage_idc):
            stage(X, 'test')
        if redirect is not None:
            assert sorted(redirect.hits) == ['sid_all_d20', 'sid_all_w192'], redirect.hits
            say('emb_test_opp read from', redirect.hits)
        P, PB = idpipe._load_params()
        lab = X.load('idc_lab_test.npz')
        lab['idx'], lab['val'] = lab['idx'][:, :idpipe.TOPM], lab['val'][:, :idpipe.TOPM]
        X.guard_lab(lab, 'idc_lab_test (as read by evid)', False)
        p, pn = idpipe.lab_probs(lab['idx'], lab['val'], P['a'], P['c0'])
        pp = idpipe.fit_get()['pp']
        Npp, pi0, nconf = idpipe.pp_tables(X, PB, pp['thr'])
        tg = X.tg
        t_cond = np.where(tg['hd'].to_numpy() == 0, 0, np.where((tg['color'] == 'B').to_numpy(), 1, 2))
        gl = idpipe.game_evidence_pp(p, pn, lab['idx'], X.plevel, t_cond[lab['rows'] - X.N], P['rho'], Npp, pi0, pp['kappa'])
        gid = lab['rows'] - X.N
        qid_of = tg.set_index('gid').loc[gid, 'question_id'].to_numpy()
        say('evid: personal profiles kappa %g from %d confident pool-B sides; %d sides; mean P(nobody) %.3f; top p > 0.5: %.3f' % (
            pp['kappa'], nconf, len(gid), pn.mean(), (p[:, 0] > 0.5).mean()))
        np.savez(os.path.join(outdir, 'game_evidence_A.npz'), gid=gid, qid=qid_of, gl=gl, p_top=p[:, 0], p_none=pn,
                 top_idx=lab['idx'][:, 0])
    finally:
        if redirect is not None:
            np.load = redirect.orig
    return gid, qid_of, gl, p[:, 0], pn


def unit_sum(qid_of, gl, ids):
    pos = pd.Series(np.arange(len(ids)), index=ids)
    assert pos.index.is_unique
    out = np.zeros((len(ids), gl.shape[1]))
    np.add.at(out, pos.loc[qid_of].to_numpy(), gl)
    return out


# ============================================================================ commands
def cmd_regress():
    import evalkit as ek
    ok = True
    # 1. stack on the Task 2 test set through stack_logp
    st, m = load_stack()
    st.verify_files(m, 'test')
    qinfo, gids, n = st.test_questions()
    lp, X, names = stack_logp(st, m, 'test', gids, n)
    ref = np.load(os.path.join(DATA, 'stack', 'test_qlogp_l1_ord_tau_full_20261110.npz'))
    assert (ref['qid'] == qinfo.question_id.to_numpy()).all()
    d = np.abs(lp - ref['logp']).max()
    say('REGRESS stack logp vs test_qlogp_l1_ord_tau_full_20261110: max |diff| %.2e' % d)
    ok &= d < 1e-9
    # 2. hand features
    g, f, nm = hand_compute(DATA)
    z = np.load(os.path.join(DATA, 'stack', 'hand_test.npz'))
    d = np.abs(z['feat'] - f).max() if (z['gid'] == g).all() else np.inf
    say('REGRESS hand features vs data/stack/hand_test.npz: max |diff| %.2e' % d)
    ok &= d == 0
    # 3. permove calibration on the stored feature files
    for name, (_, reff) in PERMOVE.items():
        featf = {'permove': 'data/preds/permove/full/feats/feat_test.npz', 'permove_pc': 'data/preds/permove/pc/feat_test.npz',
                 'permove_opp': 'data/preds/permove/full_opp/feat_test.npz', 'permove_pc_opp': 'data/preds/permove/pc_opp/feat_test.npz'}[name]
        fz, outs, _ = permove_apply(os.path.join(ROOT, featf), os.path.join(ROOT, reff))
        r = np.load(os.path.join(ROOT, reff))
        d = max(np.abs(outs['both'] - r['logp']).max(), np.abs(outs['gen'] - r['logp_gen']).max())
        say('REGRESS %s logp from %s + stored calibration: max |diff| %.2e' % (name, featf, d))
        ok &= (fz['gid'] == r['gid']).all() and d < 1e-6
    # 4. direction A on the Task 2 test set (stored embeddings, NB file nbF_test) into a scratch folder
    out = os.path.join(NEW, 'bench', 'ida_task2')
    gid, qid_of, gl, _, _ = ida(False, out)
    for f in ('enc_lab_test_e2dp.npz', 'ex_lab_test_e2dp.npz', 'idc_lab_test_e2dp.npz'):
        a, b = np.load(os.path.join(out, f)), np.load(os.path.join(DATA, 'oppid', 'all', f))
        # candidate lists must be identical; scores to float32 rounding (the first run of 2026-11-18 used exact
        # equality and failed only on |val diff| <= 6e-6 from BLAS thread order; see notes section 3)
        same = np.array_equal(a['rows'], b['rows']) and np.array_equal(a['idx'], b['idx'])
        key = 'ex' if 'ex' in b.files else 'val'
        fin = np.isfinite(b[key])
        dv = np.abs(np.where(fin, a[key].astype(np.float64) - np.where(fin, b[key], 0), 0)).max()
        same = same and (np.isfinite(a[key]) == fin).all() and dv < 1e-4
        say('REGRESS %s vs data/oppid/all/%s: rows and candidates identical, max |%s diff| %.2e -> %s' % (f, f, key, dv, same))
        ok &= bool(same)
    L = np.load(os.path.join(DATA, 'oppid', 'all', 'LL_test_e2dp.npz'))
    LLa = unit_sum(qid_of, gl, L['qid'])
    d = np.abs(LLa - L['LLa']).max()
    say('REGRESS LLa vs data/oppid/all/LL_test_e2dp.npz: max |diff| %.2e' % d)
    ok &= d < 1e-9
    # 5. S018: expected-score decoding of stack + LLa reproduces the uploaded file
    lpB = lsm(lsm(ref['logp']) + LLa[pd.Index(L['qid']).get_indexer(ref['qid'])])
    pred = ek.decode_expscore(lpB)
    sub = pd.read_csv(S018_CSV).set_index('question_id')
    same = (sub.loc[ref['qid'], 'pred_rank'].to_numpy() == np.array(LEVELS)[pred]).all()
    say('REGRESS decode_expscore(stack + LLa) == S018 upload (%s): %s' % (os.path.basename(S018_CSV), same))
    ok &= bool(same)
    say('REGRESSION %s' % ('PASS' if ok else 'FAIL'))
    if not ok:
        sys.exit(1)


def cmd_hand():
    out = os.path.join(NEW, 'stack', 'hand_test.npz')
    assert not os.path.exists(out), out
    g, f, nm = hand_compute(NEW)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez(out, gid=g, feat=f, names=nm)
    say('wrote', out, f.shape, 'means', dict(zip(nm, np.round(f.mean(0), 3))))


def cmd_permove():
    for name, (featf, reff) in PERMOVE.items():
        out = os.path.join(NEW, 'preds', '%s_test.npz' % name)
        assert not os.path.exists(out), out
        fz, outs, cals = permove_apply(os.path.join(NEW, featf), os.path.join(ROOT, reff))
        np.savez_compressed(out, gid=fz['gid'].astype(np.int64), logp=outs['both'], logp_gen=outs['gen'],
                            logp_disc=outs['disc'], feat=fz['feat'], feat_names=fz['feat_names'],
                            n_moves=fz['n_scored'], calibration=np.array(json.dumps(cals)))
        say('wrote', out, len(fz['gid']), 'games; calibration from', reff)


def cmd_ida():
    out = os.path.join(NEW, 'oppid')
    for f in ('enc_lab_test_e2dp.npz', 'ex_lab_test_e2dp.npz', 'idc_lab_test_e2dp.npz', 'game_evidence_A.npz'):
        assert not os.path.exists(os.path.join(out, f)), f
    ida(True, out)


def cmd_final():
    un, gids, n = new_units()
    st, m = load_stack()
    rep = point_sources_to_new_set(st, m)
    for s, fs in rep.items():
        say('source %-12s %s' % (s, ', '.join(fs)))
    lp, X, names = stack_logp(st, m, 't1test2', gids, n)
    ga = np.load(os.path.join(NEW, 'oppid', 'game_evidence_A.npz'), allow_pickle=True)
    assert len(np.unique(ga['gid'])) == len(gids)
    LLa = unit_sum(ga['qid'].astype(str), ga['gl'], un['id'].to_numpy())
    pA = np.exp(lsm(lp))
    pB = np.exp(lsm(lsm(lp) + LLa))
    os.makedirs(RESULTS, exist_ok=True)
    files = {}
    for tag, P in (('stack', pA), ('full', pB)):
        P = P / P.sum(1, keepdims=True)
        bad = ~np.isfinite(P).all(1)
        P[bad] = 0.1
        R = np.round(P, 6)                                   # 6 decimals; the rounding residual (<= 5e-6) goes to the
        j = R.argmax(1)                                      # largest entry so every written row sums to 1.000000
        R[np.arange(len(R)), j] += np.round(1.0 - R.sum(1), 6)
        assert (R >= 0).all() and np.abs(R - P).max() < 1e-5
        df = pd.DataFrame({'set': un['set'], 'kind': un['kind'], 'id': un['id'], 'n_games': un['n_games']})
        for j, c in enumerate(PCOLS):
            df[c] = R[:, j]
        path = os.path.join(RESULTS, 'task1_test2_rank_probs_%s.csv' % tag)
        assert not os.path.exists(path), path
        df.to_csv(path, index=False, lineterminator='\n', float_format='%.6f', encoding='utf-8')
        back = pd.read_csv(path)
        assert len(back) == 2000 and (back['id'] == un['id']).all() and list(back.columns) == ['set', 'kind', 'id', 'n_games'] + PCOLS
        rs = back[PCOLS].sum(1)
        assert np.abs(rs - 1).max() < 1e-9
        say('wrote %s: %d rows, row sums %.6f..%.6f, fallback rows %d, sha256 %s' % (
            path, len(back), rs.min(), rs.max(), int(bad.sum()), sha256(path)[:16]))
        files[tag] = dict(path=path, fallback=un['id'][bad].tolist())
    np.savez(os.path.join(NEW, 'final_posteriors.npz'), id=un['id'].to_numpy().astype(str), stack_logp=lp, LLa=LLa, X=X,
             names=np.array(names))
    json.dump({k: dict(v, sha256=sha256(v['path'])) for k, v in files.items()}, open(os.path.join(HERE, 'outputs.json'), 'w'), indent=1)


if __name__ == '__main__':
    cmd = sys.argv[1]
    {'regress': cmd_regress, 'hand': cmd_hand, 'permove': cmd_permove, 'ida': cmd_ida, 'final': cmd_final}[cmd]()
    say('done', cmd)
