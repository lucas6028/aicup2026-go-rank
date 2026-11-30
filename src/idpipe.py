"""rank-024 idpipe: the rank-020 identity pipeline as one config-driven, APPLY-ONLY program.

    python -X utf8 src/idpipe.py <cfg>[,<cfg>] <stage> [set]

It replaces running s6 / s9 / s13 / s10 / s15 / s11 / s5 of rank-020 with hard-coded modes. Nothing is fitted here:
beta, the identity-calibration model, the match softmax numbers and rho are the ones rank-020 fitted on calib with
the validation gallery (logs/trials/rank-020-opponent-identity/s5_params_idc_sim.json, s15_model_idc_sim.json).

Configs (encoder run, gallery = whose labels may be looked up, query set):
    val   data/sid/run1         gallery = part 'gallery' (train_v2 minus calib)        sets dev, calib (regression)
    xdev  data/sid/xdev_s2026   gallery = every labelled player except part 'dev'       set dev
    xho   data/sid/xho_s2026    gallery = every labelled player except part 'holdout'   set holdout
    all   data/sid/final1       gallery = every labelled player                         set test
Pool B = every training game owned by a gallery player. Products go to data/oppid/<cfg>/.

Stages:
    enc   style-encoder scores (classifier rows): enc_lab_<set>.npz (top 50), enc_lab_poolB.npz (top 12)
    nb    NB opening scores: nb_<set>.npz (dense, the config's class order), nb_poolB_top.npz (top 30)
          val / all reuse the rank-020 files; xdev / xho use the all-players profiles (final1) restricted to the
          config's classes: query sides are scored, the pool-B list is derived from nbF_poolB_top.npz
    ens   encoder + beta * NB re-ranking: ens_lab_<set>.npz, ens_lab_poolB.npz
    idc   calibrated identity model applied: idc_lab_<set>.npz
    nbq   NB question profiles (draws 0..7) against every pool-B side: nbq_q_<set>.npz
          (gallery independent: rank-020 rows are reused, only the games of the added gallery players are scored)
    evid  evidence A and B: LL_<set>.npz (LLa, LLb [8, Q, 10]; test: qid, LLa, LLb [Q, 10]). Prints NO score.
          For xho this reads nothing but the holdout draws' game lists; the labels are never used here.
    check (val, all only) regression against the rank-020 products

Every stage asserts the leak guards and prints one line starting with GUARD for each.
CPU only unless IDPIPE_DEVICE=cuda is set.

rank-024 additions (all off unless the environment variable is set; without them every stage is as above):
    IDPIPE_RUNS="val:run1,sid_val_s7_crop;xdev:xdev_s2026,sid_xdev_s7crop"   several encoders per config (folders in
          data/sid/, identical classes.txt). Score of a side = MEAN over the members of scale * cosine(embedding, class
          row). The first member is the config's primary run (train_gids, class order, games per player).
    IDPIPE_TAG=_e2     appended to the name of every product that depends on the encoder scores (enc_lab_*, ens_lab_*,
          idc_lab_*, LL_*), on write and on read. nb_* / nbq_* keep their names.
    IDPIPE_EX=1        (fit_idc only) fit the identity model with the EXEMPLAR features of stage `ex`; the fit file then
          carries "ex", and idc of every config using that fit needs ex_lab_<set> (run `ex` after `enc`).
          ex: for each of the 50 candidates of a side, its score against the candidate's individual training games
          (max cosine and log mean exp(16 (cosine - 1)), mean over the members): ex_lab_<set>.npz (trial k1).
    IDPIPE_FIT=e2      logs/trials/rank-024-loo-gallery-fpp/fit_e2.json: beta, the identity-calibration model and the
          A softmax (a, c0), fitted by the stages below; ens / idc / evid then use them instead of the rank-020 ones.
          rho, a_ref, c0_ref, aq, bq always stay rank-020's.
Fit stages (config val only: calib is outside its gallery; identity-only except fit_a, which reads CALIB labels):
    enc val    top-50 candidates of the OWN side of the encoders' held-out games -> enc_lab_val<tag>.npz
    fit_beta   rank-020 s10: beta on held-out identity          fit_idc   rank-020 s15: identity-calibration model
    fit_a      rank-020 `s5 joint ... agrid=idc`: (a, c0) by the calib cross-entropy of stack + A (draws 0-7)
    fit_pp     personal pairing profiles (trial l2): kappa by the calib cross-entropy of stack + A, after fit_a.
               The fit file then carries "pp" and evid of every config using it applies them:
               N_G[c, m] = labelled players of level m that gallery player G is known to have played (pool-B sides
               recognised with top p >= 0.8: in G's own file the recognised player's level, in other files where G
               is the recognised one the owner's level);  e[t] = p_none + sum_G p_G rho[c, t, level_G] *
               (N_G[c', t] + kappa pi0[c', level_G, t]) / ((n_G[c'] + kappa) pi0[c', level_G, t]),  pi0 = the average
               profile of G's level under the same counts.
Order in val: enc (with val) [-> ex] -> fit_beta -> fit_idc -> ens -> idc -> fit_a [-> fit_pp] -> evid.
"""
import json
import os
import sys
import time

if os.environ.get('IDPIPE_DEVICE', 'cpu') == 'cpu':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
import oppid  # noqa: E402
import evalkit as ek  # noqa: E402

ROOT = os.path.dirname(SRC)
OUT = os.path.join(oppid.DATA, 'oppid')
T20 = os.path.join(ROOT, 'logs', 'trials', 'rank-020-opponent-identity')
BETA = 0.04320382969730307            # rank-020 s10, chosen on held-out identity (validation gallery)
PARAMS = 's5_params_idc_sim.json'
IDC_MODEL = 's15_model_idc_sim.json'
TOPM, TOPS, TOPNB = 12, 50, 30
K_OPEN, MU, R_NB = 12, 3.0, 8
NEG = -1e30

CFG = {
    'val': dict(run='run1', exclude=None, only='gallery', sets=('dev', 'calib')),
    'xdev': dict(run='xdev_s2026', exclude='dev', only=None, sets=('dev',)),
    'xho': dict(run='xho_s2026', exclude='holdout', only=None, sets=('holdout',)),
    'all': dict(run='final1', exclude=None, only=None, sets=('test',)),
}
# rank-020 files that already are this config's product (name inside the config -> file in data/oppid/)
LEGACY = {
    'val': {'nb_dev.npz': 'nb_dev.npz', 'nb_calib.npz': 'nb_calib.npz', 'nb_poolB_top.npz': 'nb_poolB_top.npz',
            'nbq_q_dev.npz': 'nbq_sim_q_dev.npz', 'nbq_q_calib.npz': 'nbq_sim_q_calib.npz'},
    'all': {'nb_test.npz': 'nbF_test.npz', 'nb_poolB_top.npz': 'nbF_poolB_top.npz', 'nbq_q_test.npz': 'nbq_final_q_test.npz'},
}
T0 = time.time()
TAG = os.environ.get('IDPIPE_TAG', '')
FIT = os.environ.get('IDPIPE_FIT', '')
FIT_FILE = os.path.join(ROOT, 'logs', 'trials', 'rank-024-loo-gallery-fpp', 'fit_%s.json' % FIT) if FIT else None
TAGGED = ('enc_lab_', 'ens_lab_', 'idc_lab_', 'ex_lab_', 'LL_')        # products that depend on the encoder scores
EX = os.environ.get('IDPIPE_EX', '') == '1'       # fit_idc: fit the identity model WITH the exemplar features (stage ex)
EX_KAPPA = 16.0
EX_NAMES = ('max', 'kde16')
PP_THR = 0.8                 # personal profiles: a pool-B side counts when its first candidate has p >= PP_THR
PP_FLIP = np.array([0, 2, 1, 3])                # the game condition seen from the other side


def tagged(fname):
    """File name of a product under the active IDPIPE_TAG (unchanged for nb_* / nbq_* and when no tag is set)."""
    if TAG and fname.startswith(TAGGED) and fname.endswith('.npz') and not fname.endswith(TAG + '.npz'):
        return fname[:-4] + TAG + '.npz'
    return fname


def runs_of_cfg(name):
    """Encoder run folders (names under data/sid/) of a config: IDPIPE_RUNS or the config's single default run."""
    spec = os.environ.get('IDPIPE_RUNS', '')
    for part in [x for x in spec.split(';') if x.strip()]:
        if ':' not in part:
            raise SystemExit('idpipe: IDPIPE_RUNS must look like "val:run1,sid_val_s7_crop;xdev:..." (got %r)' % part)
        c, runs = part.split(':', 1)
        if c.strip() == name:
            out = [r.strip() for r in runs.split(',') if r.strip()]
            if not out:
                raise SystemExit('idpipe: IDPIPE_RUNS names no run for config %s' % name)
            return out
    return [CFG[name]['run']]


def fit_get(*keys):
    """The fitted numbers of IDPIPE_FIT (None when IDPIPE_FIT is not set: rank-020's constants are used)."""
    if not FIT:
        return None
    if not os.path.exists(FIT_FILE):
        raise SystemExit('idpipe: %s does not exist yet: run the fit stages in config val first' % FIT_FILE)
    j = json.load(open(FIT_FILE))
    for k in keys:
        if k not in j:
            raise SystemExit('idpipe: %s has no "%s" yet: run the fit stage that writes it (order: fit_beta, fit_idc, fit_a)' % (FIT_FILE, k))
    return j


def fit_update(**kv):
    assert FIT, 'the fit stages need IDPIPE_FIT=<name>'
    j = json.load(open(FIT_FILE)) if os.path.exists(FIT_FILE) else {}
    j.update(kv)
    j['tag'], j['runs'] = TAG, os.environ.get('IDPIPE_RUNS', '')
    json.dump(j, open(FIT_FILE + '.tmp', 'w'), indent=1)
    os.replace(FIT_FILE + '.tmp', FIT_FILE)
    say('updated', os.path.relpath(FIT_FILE, ROOT), sorted(kv))


def say(*a):
    print('[%6.0fs]' % (time.time() - T0), *a, flush=True)


def guard(cond, msg):
    assert cond, 'LEAK GUARD FAILED: ' + msg
    print('GUARD ok:', msg, flush=True)


def fail(msg):
    raise SystemExit('idpipe: ' + msg)


class Ctx:
    """Tables shared by all stages of one config."""

    def __init__(self, name):
        assert name in CFG, 'unknown config %s (have %s)' % (name, sorted(CFG))
        self.name, self.c = name, CFG[name]
        self.runs = [os.path.join(oppid.DATA, 'sid', r) for r in runs_of_cfg(name)]      # ensemble members; [0] = primary
        self.run = self.runs[0]
        self.dir = os.path.join(OUT, name)
        os.makedirs(self.dir, exist_ok=True)
        g, self.mv = oppid.load_train()
        self.g, self.N = g, len(g)
        self.part = g['player_id'].map(oppid.split_players()).to_numpy()
        self.pid, self.players = g['player_id'].factorize()
        self.is_b = (g['color'] == 'B').to_numpy()
        self.y, self.hd = g['y'].to_numpy(), g['hd'].to_numpy()
        self.plevel = np.zeros(len(self.players), int)
        self.plevel[self.pid] = self.y
        self.cond = np.where(self.hd == 0, 0, np.where(self.hd == 1, np.where(self.is_b, 1, 2), 3))
        ppart = np.empty(len(self.players), object)
        ppart[self.pid] = self.part
        self.ppart = ppart
        if self.c['only']:
            self.gal_player = ppart == self.c['only']
        elif self.c['exclude']:
            self.gal_player = ppart != self.c['exclude']
        else:
            self.gal_player = np.ones(len(self.players), bool)
        self.poolB = np.where(self.gal_player[self.pid])[0]
        self._tg = None
        self._classes = None

    # ------------------------------------------------------------------ tables
    @property
    def tg(self):
        if self._tg is None:
            self._tg, self.tmv = oppid.load_test()
        return self._tg

    def final1_classes(self):
        return [l.strip() for l in open(os.path.join(oppid.DATA, 'sid', 'final1', 'classes.txt')) if l.strip()]

    def need_run(self, *files):
        for run in self.runs:
            if not os.path.isdir(run):
                fail('encoder run folder %s does not exist yet (config %s). Put the Kaggle output there first.' % (run, self.name))
            for f in ('classes.txt', 'train_gids.npy') + files:
                if not os.path.exists(os.path.join(run, f)):
                    fail('%s is missing in %s (config %s)' % (f, run, self.name))
        if len(self.runs) > 1:
            ref = open(os.path.join(self.run, 'classes.txt')).read().split()
            for run in self.runs[1:]:
                if open(os.path.join(run, 'classes.txt')).read().split() != ref:
                    fail('ensemble members of config %s have different classes.txt: %s vs %s' % (self.name, self.run, run))

    def members(self, *files):
        """[(scale, unit classifier rows [C, E] float32, run folder)] of every ensemble member (classes checked equal)."""
        import torch
        self.need_run('best.pth', *files)
        out = []
        for run in self.runs:
            ck = torch.load(os.path.join(run, 'best.pth'), map_location='cpu', weights_only=False)
            assert ck['model']['W'].shape[0] == len(self.classes()), 'classifier rows of %s do not match classes.txt' % run
            out.append((ck['cfg']['scale'], unit(ck['model']['W'].numpy().astype(np.float32)), run))
        return out

    def val_gids(self):
        """Held-out games of the encoders (identity queries with a known answer); all members must hold out the same games."""
        v = np.load(os.path.join(self.run, 'val_gids.npy'))
        for run in self.runs[1:]:
            w = np.load(os.path.join(run, 'val_gids.npy'))
            if len(w) != len(v) or not (np.sort(w) == np.sort(v)).all():
                fail('ensemble members of config %s hold out different games (val_gids.npy): %s vs %s' % (self.name, self.run, run))
        return v

    def classes(self):
        """Class names of this config. For xdev / xho before the encoder exists: final1's classes minus the excluded part
        (asserted equal to the run's classes.txt once it is there)."""
        if self._classes is None:
            f = os.path.join(self.run, 'classes.txt')
            have = [l.strip() for l in open(f) if l.strip()] if os.path.exists(f) else None
            if self.c['exclude']:
                ex = set(self.players[self.ppart == self.c['exclude']])
                exp = [p for p in self.final1_classes() if p not in ex]
                if have is not None:
                    assert have == exp, 'classes.txt of %s is not final1 classes minus the %s players' % (self.run, self.c['exclude'])
                have = exp
            if have is None:
                fail('no classes.txt in %s (config %s)' % (self.run, self.name))
            self._classes = have
            self.cls_pid = pd.Index(self.players).get_indexer(have)
            assert (self.cls_pid >= 0).all()
            self.cls_of_pid = np.full(len(self.players), -1)
            self.cls_of_pid[self.cls_pid] = np.arange(len(have))
            guard(self.gal_player[self.cls_pid].all(), '%s: all %d classes are gallery players' % (self.name, len(have)))
            if self.c['exclude']:
                guard(not (self.ppart[self.cls_pid] == self.c['exclude']).any(), '%s: part %s has zero classes' % (self.name, self.c['exclude']))
        return self._classes

    def draws(self, s, R=None):
        if s == 'calib':
            import stacker
            d = stacker.calib_draws(R=200, seed=0)
        else:
            d = ek.make_draws(s, R=200)
        if R is None:
            return d
        return dict(pid=d['pid'][:R], label=d['label'][:R], n=d['n'][:R], gids=d['gids'][:d['goff'][R]], goff=d['goff'][:R + 1])

    def query_rows(self, s):
        """Games whose opponent side is to be recognised (rows >= N are test games)."""
        assert s in self.c['sets'], 'config %s has no set %s' % (self.name, s)
        if s == 'calib':
            import stacker
            rows = pd.read_csv(stacker.CALIB_POOL)['gid'].to_numpy(np.int64)
        elif s == 'test':
            return self.N + self.tg['gid'].to_numpy(np.int64)
        else:
            rows = np.unique(ek.make_draws(s, R=200)['gids'])
        guard((self.part[rows] == s).all() and not self.gal_player[self.pid[rows]].any(),
              '%s/%s: all %d query games belong to part %s, none to a gallery player' % (self.name, s, len(rows), s))
        return rows

    def test_questions(self):
        tg = self.tg
        q = tg.sort_values(['question_id', 'k'])
        grp = q.groupby('question_id', sort=False)
        qid = list(grp.groups.keys())
        return dict(pid=np.array([qid]), label=np.full((1, len(qid)), -1), n=np.array([[len(grp.get_group(x)) for x in qid]]),
                    gids=self.N + q['gid'].to_numpy(np.int64))

    # ------------------------------------------------------------------ files
    def path(self, fname):
        leg = LEGACY.get(self.name, {}).get(fname)
        return os.path.join(OUT, leg) if leg else os.path.join(self.dir, tagged(fname))

    def load(self, fname, need=True):
        p = self.path(fname)
        if not os.path.exists(p):
            if need:
                fail('%s is missing: run the stage that writes it first' % p)
            return None
        z = np.load(p)
        return {k: z[k] for k in z.files}

    def save(self, fname, **arrs):
        assert fname not in LEGACY.get(self.name, {}), 'refusing to overwrite a rank-020 file'
        p = os.path.join(self.dir, tagged(fname))
        np.savez(p + '.tmp.npz', **arrs)
        os.replace(p + '.tmp.npz', p)
        say('wrote', os.path.relpath(p, ROOT), {k: v.shape for k, v in arrs.items() if hasattr(v, 'shape') and v.ndim})

    def guard_lab(self, d, what, pool):
        idx, val, rows = d['idx'], d['val'], d['rows']
        ok = np.isfinite(val)
        guard(self.gal_player[idx[ok]].all(), '%s %s: every candidate is a gallery player' % (self.name, what))
        if pool:
            guard(self.gal_player[self.pid[rows]].all() and len(rows) == len(self.poolB) and (rows == self.poolB).all(),
                  '%s %s: rows are exactly pool B (%d games of gallery players)' % (self.name, what, len(rows)))
            guard(not ((idx == self.pid[rows][:, None]) & ok).any(), '%s %s: no side has its own owner as a candidate' % (self.name, what))


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


# =============================================================================================== stage enc (s6, variant w)
def stage_enc(X, only=None):
    import torch
    X.classes()
    mem = X.members('emb_train_opp.npy')
    dev = torch.device(os.environ.get('IDPIPE_DEVICE', 'cpu'))
    Wts = [torch.as_tensor(W, device=dev) for _, W, _ in mem]
    opps = [np.load(os.path.join(run, 'emb_train_opp.npy'), mmap_mode='r') for _, _, run in mem]
    assert all(o.shape[0] == X.N for o in opps)
    if len(mem) > 1:
        say('%s enc: ensemble of %d encoders (mean of the scores): %s' % (X.name, len(mem), [os.path.basename(r) for _, _, r in mem]))
    sets = {}
    for s in X.c['sets']:
        if only in (None, s):
            sets[s] = X.query_rows(s)
    if only in (None, 'poolB'):
        sets['poolB'] = X.poolB
    if only == 'val' or (only is None and FIT and X.name == 'val'):
        # identity queries with a known answer: the OWN side of the encoders' held-out games, nothing masked (s6)
        if X.name != 'val':
            fail('enc val (the identity fit set) exists in config val only')
        sets['val'] = X.val_gids()
        guard(X.gal_player[X.pid[sets['val']]].all(), '%s enc val: the held-out games belong to gallery players' % X.name)
    t_opps = [np.load(os.path.join(run, 'emb_test_opp.npy'), mmap_mode='r') for _, _, run in mem] if 'test' in sets else None
    owns = [np.load(os.path.join(run, 'emb_train_own.npy'), mmap_mode='r') for _, _, run in mem] if 'val' in sets else None
    col_of_pid = X.cls_of_pid
    for name, rows in sets.items():
        k = TOPM if name == 'poolB' else TOPS
        idx = np.zeros((len(rows), k), np.int32)
        val = np.zeros((len(rows), k), np.float32)
        for s0 in range(0, len(rows), 8192):
            r = rows[s0:s0 + 8192]
            S = None
            for mi, (scale, _, run) in enumerate(mem):
                if name == 'test':
                    eo = np.asarray(t_opps[mi][r - X.N], np.float32)
                elif name == 'val':
                    o_ = np.argsort(r, kind='stable')
                    eo = np.empty((len(r), owns[mi].shape[1]), np.float32)
                    eo[o_] = np.asarray(owns[mi][r[o_]], np.float32)
                else:
                    eo = np.asarray(opps[mi][r], np.float32)
                if name != 'test':
                    assert np.abs(eo).sum(1).min() > 0, 'an embedding row is all zero (not embedded by %s): %s' % (run, name)
                Sm = scale * torch.as_tensor(eo, device=dev) @ Wts[mi].T
                S = Sm if S is None else S + Sm
            if len(mem) > 1:
                S = S / len(mem)
            if name not in ('test', 'val'):
                tp = col_of_pid[X.pid[r]]
                m = tp >= 0
                S[torch.as_tensor(np.where(m)[0], device=dev), torch.as_tensor(tp[m], device=dev)] = -float('inf')
            v, i = S.topk(k, dim=1)
            idx[s0:s0 + 8192] = X.cls_pid[i.cpu().numpy()]
            val[s0:s0 + 8192] = v.cpu().numpy()
        d = dict(rows=rows, idx=idx, val=val)
        X.guard_lab(d, 'enc_lab_' + name, name == 'poolB')
        X.save('enc_lab_%s.npz' % name, **d)


# =============================================================================================== stage nb (s9 / s13)
def _first(X):
    ft = oppid.first_plies(X.mv, X.g['start'].to_numpy(), 2 * K_OPEN + 2)
    tg = X.tg
    fe = oppid.first_plies(X.tmv, tg['start'].to_numpy(), 2 * K_OPEN + 2)
    return ft, fe


def stage_nb(Xs):
    """xdev / xho only (val and all reuse the rank-020 files). Profiles = final1's (all-players) NB profiles."""
    Xs = [X for X in Xs if X.name not in LEGACY]
    if not Xs:
        say('nb: this config reuses the rank-020 NB files; nothing to do')
        return
    X0 = Xs[0]
    f1 = X0.final1_classes()
    f1_pid = pd.Index(X0.players).get_indexer(f1)
    f1_of_pid = np.full(len(X0.players), -1)
    f1_of_pid[f1_pid] = np.arange(len(f1))
    train_gids = np.load(os.path.join(oppid.DATA, 'sid', 'final1', 'train_gids.npy'))
    in_train = np.zeros(X0.N, bool)
    in_train[train_gids] = True
    # ---- the pool-B list, derived from the all-players file
    top = np.load(os.path.join(OUT, 'nbF_poolB_top.npz'))
    rows_all, ti, tv = top['rows'], top['idx'].astype(np.int64), top['val']
    assert (rows_all == np.arange(X0.N)).all()
    for X in Xs:
        classes = X.classes()
        col = np.asarray([X.cls_of_pid[p] for p in f1_pid])            # final1 class -> this config's class (-1 = left out)
        assert (np.sort(col[col >= 0]) == np.arange(len(classes))).all()
        r = X.poolB
        ci = col[ti[r]]
        v = tv[r].astype(np.float32)
        ok = (ci >= 0) & np.isfinite(v)
        order = np.argsort(~ok, axis=1, kind='stable')                   # valid candidates first, their order kept
        ci, v, ok = np.take_along_axis(ci, order, 1), np.take_along_axis(v, order, 1), np.take_along_axis(ok, order, 1)
        nvalid = ok.sum(1)
        assert nvalid.min() >= 1
        last = np.take_along_axis(ci, (nvalid - 1)[:, None], 1)
        ci = np.where(ok, ci, last)                                      # padding: repeat the last valid class, score -inf
        v = np.where(ok, v, -np.inf)
        say('%s nb_poolB_top derived: %d rows; valid candidates per row min %d mean %.2f' % (X.name, len(r), nvalid.min(), nvalid.mean()))
        guard(X.gal_player[X.cls_pid[ci]].all() and X.gal_player[X.pid[r]].all(), '%s nb_poolB_top: rows and candidates are gallery players' % X.name)
        guard(not (X.cls_pid[ci] == X.pid[r][:, None]).any(), '%s nb_poolB_top: no side has its own owner as a candidate' % X.name)
        X.save('nb_poolB_top.npz', rows=r, idx=ci.astype(np.int16), val=v.astype(np.float16))
    del top, ti, tv
    # ---- dense scores of the query opponent sides (s9 with the final1 profiles)
    jobs = [(X, s, X.query_rows(s)) for X in Xs for s in X.c['sets']]
    out = [np.zeros((len(r), len(f1)), np.float16) for _, _, r in jobs]
    ft, fe = _first(X0)
    for black in (True, False):                                          # colour of the QUERY (opponent) side
        T = oppid.CondTokens([ft, fe], black, K=K_OPEN)
        rows = np.where(in_train & (X0.is_b == black))[0]
        M = oppid.CondMatcher(T, rows, f1_of_pid[X0.pid[rows]], len(f1), mu=MU)
        say('nb profiles', 'B' if black else 'W', len(rows), 'games')
        for j, (X, s, r) in enumerate(jobs):
            sel = np.where(~X.is_b[r] == black)[0]
            for s0 in range(0, len(sel), 1000):
                ii = sel[s0:s0 + 1000]
                out[j][ii] = M.scores(r[ii]).astype(np.float16)
            say('  scored', X.name, s, 'B' if black else 'W', len(sel))
        del M, T
    for j, (X, s, r) in enumerate(jobs):
        cols = pd.Index(f1).get_indexer(X.classes())
        assert (cols >= 0).all()
        X.save('nb_%s.npz' % s, rows=r, score=np.ascontiguousarray(out[j][:, cols]))


# =============================================================================================== stage ens (s10)
def _both(X, lab, nb):
    assert (lab['rows'] == nb['rows']).all(), 'row order differs'
    idx, nn = lab['idx'], lab['val'].astype(np.float64)
    c = X.cls_of_pid[idx]
    assert (c >= 0).all()
    assert nb['score'].shape[1] == len(X.classes())
    return idx, nn, np.take_along_axis(nb['score'], c, 1).astype(np.float64)


def stage_ens(X, only=None):
    import torch
    X.classes()
    fj = fit_get('beta')
    BETA = fj['beta'] if fj else globals()['BETA']          # rank-020's beta unless IDPIPE_FIT names a fitted one
    for s in X.c['sets']:
        if only not in (None, s):
            continue
        lab = X.load('enc_lab_%s.npz' % s)
        idx, n1, n2 = _both(X, lab, X.load('nb_%s.npz' % s))
        sc = n1 + BETA * n2
        o = np.argsort(-sc, axis=1)
        d = dict(rows=lab['rows'], idx=np.take_along_axis(idx, o, 1), val=np.take_along_axis(sc, o, 1).astype(np.float32))
        X.guard_lab(d, 'ens_lab_' + s, False)
        X.save('ens_lab_%s.npz' % s, beta=BETA, **d)
    if only not in (None, 'poolB'):
        return
    mem = X.members('emb_train_opp.npy')
    dev = torch.device(os.environ.get('IDPIPE_DEVICE', 'cpu'))
    if len(mem) == 1:                                        # single encoder: exactly the rank-020 arithmetic
        ck = torch.load(os.path.join(X.run, 'best.pth'), map_location='cpu', weights_only=False)
        Ws = [torch.nn.functional.normalize(ck['model']['W'].float(), dim=1).to(dev)]
    else:
        Ws = [torch.as_tensor(W, device=dev) for _, W, _ in mem]
    scales = [sc_ for sc_, _, _ in mem]
    opps = [np.load(os.path.join(run, 'emb_train_opp.npy'), mmap_mode='r') for _, _, run in mem]
    lab, nbp = X.load('enc_lab_poolB.npz'), X.load('nb_poolB_top.npz')
    rows = lab['rows']
    assert (rows == nbp['rows']).all() and (rows == X.poolB).all()
    M = lab['idx'].shape[1]
    idx_o = np.zeros((len(rows), M), np.int32)
    val_o = np.zeros((len(rows), M), np.float32)
    for s0 in range(0, len(rows), 4096):
        sl = slice(s0, s0 + 4096)
        c_nn = torch.as_tensor(X.cls_of_pid[lab['idx'][sl]], device=dev)
        v_nn = torch.as_tensor(lab['val'][sl], device=dev)
        c_nb = torch.as_tensor(nbp['idx'][sl].astype(np.int64), device=dev)
        v_nb = torch.as_tensor(nbp['val'][sl].astype(np.float32), device=dev)
        ok = torch.isfinite(v_nb)                                        # derived lists are padded with -inf at the tail
        bound = v_nb.gather(1, (ok.sum(1, keepdim=True) - 1).clamp(min=0))                 # last valid NB score (legacy: the 30th)
        nn_for_nb = 0.0
        for scale, W, opp in zip(scales, Ws, opps):         # encoder score of the NB candidates: mean over the members
            e = torch.as_tensor(np.asarray(opp[rows[sl]], np.float32), device=dev)
            nn_for_nb = nn_for_nb + scale * torch.einsum('ne,nke->nk', e, W[c_nb])
        if len(Ws) > 1:
            nn_for_nb = nn_for_nb / len(Ws)
        same = (c_nn[:, :, None] == c_nb[:, None, :]) & ok[:, None, :]
        nb_for_nn = torch.where(same.any(2), (same.float() * torch.nan_to_num(v_nb, neginf=0.0)[:, None, :]).sum(2), bound.expand(-1, M))
        comb = torch.cat([v_nn + BETA * nb_for_nn, nn_for_nb + BETA * v_nb], 1)
        comb[:, M:][same.any(1)] = -float('inf')
        comb = torch.nan_to_num(comb, nan=-float('inf'))
        cand = torch.cat([c_nn, c_nb], 1)
        v, i = comb.topk(M, dim=1)
        idx_o[sl] = X.cls_pid[torch.gather(cand, 1, i).cpu().numpy()]
        val_o[sl] = v.cpu().numpy()
    d = dict(rows=rows, idx=idx_o, val=val_o)
    X.guard_lab(d, 'ens_lab_poolB', True)
    X.save('ens_lab_poolB.npz', beta=BETA, **d)


# =============================================================================================== stage idc (s15, apply)
def _idc_features(idx, nn, nbs, norm, ngames, ex=None):
    """rank-020 s15 features. ex [n, M, len(EX_NAMES)] (stage ex) adds, per exemplar score: z, z - best z, is-first,
    is-first and encoder-first (candidates); best z, gap 1-2, best is the encoder's first (nobody)."""
    valid = np.isfinite(nn)
    if norm is None:                                        # fitting (s15): the normalisation comes from the fit set itself
        nn0 = np.where(valid, nn, np.nan)
        norm = dict(nn_mu=float(np.nanmean(nn0)), nn_sd=float(np.nanstd(nn0)), nb_mu=float(nbs.mean()), nb_sd=float(nbs.std()))
        if ex is not None:
            for k in range(ex.shape[2]):
                norm['ex%d_mu' % k], norm['ex%d_sd' % k] = float(ex[..., k][valid].mean()), float(ex[..., k][valid].std())
        return _idc_features(idx, nn, nbs, norm, ngames, ex) + (norm,)
    zn = (np.where(valid, nn, norm['nn_mu']) - norm['nn_mu']) / norm['nn_sd']
    zb = (nbs - norm['nb_mu']) / norm['nb_sd']
    zb_v = np.where(valid, zb, -1e9)
    nn_best = zn[:, :1]
    nb_order = np.argsort(-zb_v, axis=1)
    nb_best = np.take_along_axis(zb_v, nb_order[:, :1], 1)
    nb_second = np.take_along_axis(zb_v, nb_order[:, 1:2], 1)
    is_nn1 = np.zeros_like(zn)
    is_nn1[:, 0] = 1.0
    is_nb1 = np.zeros_like(zn)
    is_nb1[np.arange(len(zn)), nb_order[:, 0]] = 1.0
    phi = np.stack([zn, zb, zn - nn_best, zb - nb_best, is_nn1, is_nb1, is_nn1 * is_nb1, np.log1p(ngames[idx]) - 4.0], 2)
    agree = (nb_order[:, 0] == 0).astype(np.float64)
    psi = np.stack([np.ones(len(zn)), nn_best[:, 0], nb_best[:, 0], zn[:, 0] - zn[:, 1], (nb_best - nb_second)[:, 0], agree], 1)
    if ex is not None:
        cp, cs = [phi], [psi]
        for k in range(ex.shape[2]):
            z = np.where(valid, (ex[..., k].astype(np.float64) - norm['ex%d_mu' % k]) / norm['ex%d_sd' % k], -1e9)
            o = np.argsort(-z, axis=1)
            best, second = np.take_along_axis(z, o[:, :1], 1), np.take_along_axis(z, o[:, 1:2], 1)
            first = np.zeros_like(z)
            first[np.arange(len(z)), o[:, 0]] = 1.0
            cp.append(np.stack([np.where(valid, z, 0.0), np.where(valid, z - best, 0.0), first, first * is_nn1], 2))
            cs.append(np.stack([best[:, 0], (best - second)[:, 0], (o[:, 0] == 0).astype(np.float64)], 1))
        phi, psi = np.concatenate(cp, 2), np.concatenate(cs, 1)
    return phi, psi, valid


def _ex_for(X, s, lab):
    """Exemplar features of set s, aligned with the candidate lists of enc_lab_<s>."""
    ex = X.load('ex_lab_%s.npz' % s)
    if not ((ex['rows'] == lab['rows']).all() and (ex['idx'] == lab['idx']).all()):
        fail('ex_lab_%s of config %s does not match enc_lab_%s: run `ex` again after `enc`' % (s, X.name, s))
    assert list(ex['names']) == list(EX_NAMES)
    return ex['ex']


def stage_ex(X, only=None):
    """Exemplar scores (trial k1): every candidate of a side against his individual training games (own sides the encoders
    trained on). Identity only; the query games never are among the exemplars (asserted)."""
    X.classes()
    X.need_run('emb_train_own.npy')
    tr = np.load(os.path.join(X.run, 'train_gids.npy'))
    for run in X.runs[1:]:
        if not (np.load(os.path.join(run, 'train_gids.npy')) == tr).all():
            fail('ensemble members of config %s trained on different games (train_gids.npy)' % X.name)
    guard(X.gal_player[X.pid[tr]].all(), '%s ex: the exemplars are games of gallery players only (%d games)' % (X.name, len(tr)))
    o = np.argsort(X.pid[tr], kind='stable')
    egid = tr[o]
    ep = X.pid[egid]
    start, end = np.searchsorted(ep, np.arange(len(X.players))), np.searchsorted(ep, np.arange(len(X.players)), side='right')
    so = np.argsort(egid)
    E = []
    for run in X.runs:
        m = np.load(os.path.join(run, 'emb_train_own.npy'), mmap_mode='r')
        e = np.empty((len(tr), m.shape[1]), np.float32)
        e[so] = np.asarray(m[egid[so]], np.float32)
        E.append(unit(e))
    sets = [s for s in X.c['sets'] if only in (None, s)]
    if only == 'val' or (only is None and FIT and X.name == 'val'):
        sets.append('val')
    for s in sets:
        lab = X.load('enc_lab_%s.npz' % s)
        rows, idx = lab['rows'], lab['idx']
        valid = np.isfinite(lab['val'])
        if s == 'test':
            guard((rows >= X.N).all(), '%s ex test: the query sides are test games' % X.name)
        else:
            guard(not np.isin(rows, tr).any(), '%s ex %s: no query game is among the exemplars' % (X.name, s))
        Q = []
        for run in X.runs:
            if s == 'test':
                q = np.asarray(np.load(os.path.join(run, 'emb_test_opp.npy'), mmap_mode='r')[rows - X.N], np.float32)
            else:
                m = np.load(os.path.join(run, 'emb_train_%s.npy' % ('own' if s == 'val' else 'opp')), mmap_mode='r')
                oq = np.argsort(rows, kind='stable')
                q = np.empty((len(rows), m.shape[1]), np.float32)
                q[oq] = np.asarray(m[rows[oq]], np.float32)
            Q.append(unit(q))
        ex = np.zeros(idx.shape + (len(EX_NAMES),), np.float32)
        for i in range(len(rows)):
            c = idx[i][valid[i]]
            a, b = start[c], end[c]
            ln = b - a
            assert (ln > 0).all(), 'a candidate has no training game'
            rr = np.concatenate([np.arange(x, y) for x, y in zip(a, b)])
            off = np.concatenate([[0], np.cumsum(ln)[:-1]])
            f = np.zeros((len(c), len(EX_NAMES)))
            for Em, q in zip(E, Q):
                sc = (Em[rr] @ q[i]).astype(np.float64)
                f[:, 0] += np.maximum.reduceat(sc, off)
                f[:, 1] += np.log(np.add.reduceat(np.exp(EX_KAPPA * (sc - 1.0)), off) / ln)
            ex[i, valid[i]] = f / len(E)
        X.save('ex_lab_%s.npz' % s, rows=rows, idx=idx, ex=ex, names=np.array(EX_NAMES))
        say('%s ex %s: %d sides, mean max-cosine of the first candidate %.3f, of the others %.3f' % (
            X.name, s, len(rows), ex[:, 0, 0].mean(), ex[:, 1:, 0].mean()))


def stage_idc(X, only=None):
    X.need_run()
    X.classes()
    mj = fit_get('w', 'v', 'norm') or json.load(open(os.path.join(T20, IDC_MODEL)))
    w, v, norm = np.asarray(mj['w'], np.float64), np.asarray(mj['v'], np.float64), mj['norm']
    tr = np.load(os.path.join(X.run, 'train_gids.npy'))
    guard(X.gal_player[X.pid[tr]].all(), '%s: the encoder trained on gallery players only (%d games)' % (X.name, len(tr)))
    ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
    for s in X.c['sets']:
        if only not in (None, s):
            continue
        lab = X.load('enc_lab_%s.npz' % s)
        idx, nn, nbs = _both(X, lab, X.load('nb_%s.npz' % s))
        ex = _ex_for(X, s, lab) if mj.get('ex') else None
        phi, psi, valid = _idc_features(idx, nn, nbs, norm, ngames, ex)
        assert phi.shape[2] == len(w) and psi.shape[1] == len(v), 'the identity model and its features do not match'
        li = np.where(valid, (phi * w).sum(-1), -1e9)
        lg = np.concatenate([li, (psi * v).sum(-1, keepdims=True)], 1)
        rel = lg[:, :-1] - lg[:, -1:]
        o = np.argsort(-rel, axis=1)
        d = dict(rows=lab['rows'], idx=np.take_along_axis(idx, o, 1), val=np.take_along_axis(rel, o, 1).astype(np.float32))
        X.guard_lab(d, 'idc_lab_' + s, False)
        X.save('idc_lab_%s.npz' % s, **d)
        p = np.exp(lg - lg.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        ptop = p[:, :-1].max(1)
        say('%s idc %s: %d sides | mean P(nobody) %.3f | share top p > 0.5: %.3f, > 0.9: %.3f (label-free)' % (
            X.name, s, len(idx), p[:, -1].mean(), (ptop > 0.5).mean(), (ptop > 0.9).mean()))


# =============================================================================================== stage nbq (s11)
def stage_nbq(Xs):
    Xs = [X for X in Xs if X.name not in LEGACY]
    if not Xs:
        say('nbq: this config reuses the rank-020 question files; nothing to do')
        return
    X0 = Xs[0]
    N = X0.N
    legacy_file = {'dev': 'nbq_sim_q_dev.npz', 'holdout': 'nbq_simho_q_holdout.npz'}
    leg_rows = np.where(X0.part == 'gallery')[0]
    new_rows = np.where(X0.part != 'gallery')[0]                       # games of calib, dev and holdout players
    side_black_of = np.concatenate([X0.is_b, (X0.tg['color'] == 'B').to_numpy()])
    chk = np.sort(np.random.default_rng(0).choice(leg_rows, 3000, replace=False))      # regression sample of legacy rows
    rows_sc = np.concatenate([new_rows, chk])
    qsets, meta, off = {}, {}, 0
    for X in Xs:
        s = X.c['sets'][0]
        d = X.draws(s, R_NB)
        guard((X.part[d['gids']] == s).all(), '%s nbq: question games all belong to part %s' % (X.name, s))
        R, Q = d['n'].shape
        qcol = side_black_of[d['gids'][np.concatenate([[0], np.cumsum(d['n'].ravel())[:-1]])]].reshape(R, Q)
        qsets[X.name] = d
        meta[X.name] = dict(off=off, R=R, Q=Q, black=qcol, game_prof=off + np.repeat(np.arange(R * Q), d['n'].ravel()))
        off += R * Q
    NPROF = off
    out = {k: dict(qi=np.full((len(rows_sc), m['R'], 2), -1, np.int16), qv=np.full((len(rows_sc), m['R'], 2), -1e9, np.float32)) for k, m in meta.items()}
    all_games = np.concatenate([d['gids'] for d in qsets.values()])
    all_prof = np.concatenate([m['game_prof'] for m in meta.values()])
    prof_black = np.concatenate([m['black'].ravel() for m in meta.values()])
    say('nbq: profiles', NPROF, 'question games', len(all_games), 'rows to score', len(rows_sc))
    ft, fe = _first(X0)
    for black in (True, False):                                          # colour of the QUERY side = colour of the question
        T = oppid.CondTokens([ft, fe], black, K=K_OPEN)
        keep = side_black_of[all_games] == black
        M = oppid.CondMatcher(T, all_games[keep], all_prof[keep], NPROF, mu=MU)
        say('tokens + profiles', 'B' if black else 'W', int(keep.sum()), 'games')
        sel = np.where(side_black_of[rows_sc] != black)[0]
        bad = ~prof_black if black else prof_black
        for s0 in range(0, len(sel), 1000):
            ii = sel[s0:s0 + 1000]
            S = M.scores(rows_sc[ii])
            S[:, bad] = -1e9
            for k, m in meta.items():
                blk = S[:, m['off']:m['off'] + m['R'] * m['Q']].reshape(len(ii), m['R'], m['Q'])
                part2 = np.argpartition(-blk, 1, axis=2)[:, :, :2]
                v = np.take_along_axis(blk, part2, 2)
                o = np.argsort(-v, axis=2)
                out[k]['qi'][ii] = np.take_along_axis(part2, o, 2)
                out[k]['qv'][ii] = np.take_along_axis(v, o, 2)
            if (s0 // 1000) % 50 == 0:
                say('  scored', s0 + len(ii), '/', len(sel))
        del M, T
    for X in Xs:
        s = X.c['sets'][0]
        o, m, d = out[X.name], meta[X.name], qsets[X.name]
        o['qi'][o['qv'] < -1e8] = -1
        z = np.load(os.path.join(OUT, legacy_file[s]))
        lrows, lqi, lqv = z['rows'], z['qi'], z['qv']
        assert (lrows == leg_rows).all() and (z['pid'] == d['pid']).all() and (z['n'] == d['n']).all() and (z['black'] == m['black']).all()
        # regression on the sample of legacy rows
        pos = np.searchsorted(lrows, chk)
        a_v, b_v = o['qv'][len(new_rows):], lqv[pos]
        dv = np.abs(np.where(a_v < -1e8, 0, a_v) - np.where(b_v < -1e8, 0, b_v)).max()
        same_i = (o['qi'][len(new_rows):] == lqi[pos]).mean()
        say('%s nbq regression on %d rank-020 rows: max |qv diff| %.2e, qi equal %.5f' % (X.name, len(chk), dv, same_i))
        assert dv < 1e-3, 'nbq does not reproduce the rank-020 scores'
        use_new = X.gal_player[X.pid[new_rows]]                         # drop the games of the left-out part
        rows = np.concatenate([lrows, new_rows[use_new]])
        qi = np.concatenate([lqi, o['qi'][:len(new_rows)][use_new]])
        qv = np.concatenate([lqv, o['qv'][:len(new_rows)][use_new]])
        srt = np.argsort(rows, kind='stable')
        rows, qi, qv = rows[srt], qi[srt], qv[srt]
        guard(len(rows) == len(X.poolB) and (rows == X.poolB).all(), '%s nbq_q_%s: rows are exactly pool B (%d games; %d from rank-020, %d new)' % (
            X.name, s, len(rows), len(lrows), int(use_new.sum())))
        X.save('nbq_q_%s.npz' % s, rows=rows, qi=qi, qv=qv, pid=d['pid'], label=d['label'], n=d['n'], black=m['black'])


# =============================================================================================== stage evid (s5, apply)
def _load_params(legacy_a=False):
    Pj = json.load(open(os.path.join(T20, PARAMS)))
    P = dict(a=Pj['a'], c0=Pj['c0'], aq=Pj['aq'], bq=Pj['bq'], rho=np.array(Pj['rho']), use_b=Pj.get('use_b', True))
    PB = dict(P, a=Pj.get('a_ref', Pj['a']), c0=Pj.get('c0_ref', Pj['c0']))       # pool-B competition scale (encoder + NB scores)
    if not legacy_a and FIT:                                 # the A softmax fitted for these encoder scores (stage fit_a)
        fj = fit_get('a', 'c0')
        P = dict(P, a=float(fj['a']), c0=float(fj['c0']))
    return P, PB


def lab_probs(idx, val, a, c0):
    lg = a * val.astype(np.float64)
    lg[~np.isfinite(lg)] = NEG
    mx = np.maximum(lg.max(1), c0)
    e = np.exp(lg - mx[:, None])
    en = np.exp(c0 - mx)
    Z = e.sum(1) + en
    return e / Z[:, None], en / Z


def game_evidence_A(p, pn, lev, c, rho):
    out = np.empty((len(p), 10))
    rf = rho.ravel()
    base = c[:, None] * 100 + lev
    for t in range(10):
        out[:, t] = np.log(pn + (p * rf[base + 10 * t]).sum(1))
    return out


def pp_tables(X, PB, thr=PP_THR):
    """Personal pairing profiles: (N [players, 4, 10], pi0 [4, 10, 10], number of confident sides).
    Built from the config's gallery files only; every counted label is a gallery player's."""
    labB = X.load('ens_lab_poolB.npz')
    idx, val = labB['idx'][:, :TOPM], labB['val'][:, :TOPM]
    X.guard_lab(dict(rows=labB['rows'], idx=idx, val=val), 'ens_lab_poolB (as read by the personal profiles)', True)
    p, _ = lab_probs(idx, val, PB['a'], PB['c0'])
    k = p[:, 0] >= thr
    rows, who, w = labB['rows'][k], idx[k, 0], p[k, 0]
    owner = X.pid[rows]
    guard(X.gal_player[owner].all() and X.gal_player[who].all() and (owner != who).all(),
          '%s personal profiles: counts come from gallery files and gallery players only, never a player against himself' % X.name)
    N = np.zeros((len(X.players), 4, 10))
    np.add.at(N, (owner, X.cond[rows], X.plevel[who]), w)                   # G's own file: the recognised player's level
    np.add.at(N, (who, PP_FLIP[X.cond[rows]], X.plevel[owner]), w)          # another file where G is recognised: its owner's level
    Pm = N.sum(0) + 0.5
    Pm /= Pm.sum(1, keepdims=True)
    tab = _load_params()[0]['rho'] * Pm[:, None, :]
    tab = tab / tab.sum(2, keepdims=True)
    emp = np.zeros((4, 10, 10))
    np.add.at(emp, (np.repeat(np.arange(4), len(X.players)), np.tile(X.plevel, 4)), N.transpose(1, 0, 2).reshape(-1, 10))
    pi0 = (emp + 5.0 * tab) / (emp.sum(2, keepdims=True) + 5.0)
    return N, pi0, int(k.sum())


def game_evidence_pp(p, pn, idx, plevel, c, rho, N, pi0, kappa):
    """game_evidence_A with every candidate's level evidence multiplied by his personal profile ratio."""
    cf = PP_FLIP[c]
    lev = plevel[idx]
    base = np.stack([rho.ravel()[c[:, None] * 100 + lev + 10 * t] for t in range(10)], 2)          # rho[c, t, lev]: [n, M, 10]
    Ng = N[idx, cf[:, None]]
    p0 = pi0[cf[:, None], lev]
    r = (Ng + kappa * p0) / ((Ng.sum(2)[..., None] + kappa) * p0)
    return np.log(pn[:, None] + (p[..., None] * base * r).sum(1))


def evidence_B(X, q, lab, P, stats=None):
    rows = q['rows']
    assert (rows == lab['rows']).all()
    R, Q = q['n'].shape
    lgl = P['a'] * lab['val'].astype(np.float64)
    lgl[~np.isfinite(lgl)] = NEG
    mx = np.maximum(lgl.max(1), P['c0'])
    base = np.exp(lgl - mx[:, None]).sum(1) + np.exp(P['c0'] - mx)
    lG, cG = X.y[rows], X.cond[rows]
    rho = P['rho']
    LL = np.zeros((R, Q, 10))
    WS, N50 = np.zeros((R, Q)), np.zeros((R, Q))
    v0 = q['qv'][:, :, 0]
    t_low = float(np.quantile(v0[::11][v0[::11] > -1e8], 0.70))
    for r in range(R):
        c = np.flatnonzero(v0[:, r] > t_low)
        qi, qv = q['qi'][c, r], q['qv'][c, r].astype(np.float64)
        with np.errstate(under='ignore'):
            e = np.exp(np.clip(P['aq'] * qv + P['bq'] - mx[c, None], -700.0, 50.0)) * (qi >= 0)
        Z = base[c] + e.sum(1)
        qq, ww, ss = [], [], []
        for k in range(2):
            w = e[:, k] / Z
            m = (qi[:, k] >= 0) & (w > 1e-4)
            qq.append(qi[m, k].astype(np.int64))
            ww.append(w[m])
            ss.append(c[m])
        qq, ww, ss = np.concatenate(qq), np.concatenate(ww), np.concatenate(ss)
        if not len(qq):
            continue
        WS[r] = np.bincount(qq, weights=ww, minlength=Q)
        N50[r] = np.bincount(qq, weights=(ww > 0.5).astype(float), minlength=Q)
        # several games against the same labelled player carry ONE label (rank-020 DEDUPE)
        key = (qq * len(X.players) + X.pid[rows[ss]]) * 4 + cG[ss]
        uk, inv = np.unique(key, return_inverse=True)
        wg = 1.0 - np.exp(np.bincount(inv, weights=np.log1p(-np.minimum(ww, 1 - 1e-9))))
        first = np.zeros(len(uk), np.int64)
        first[inv] = np.arange(len(inv))
        qg, sg = qq[first], ss[first]
        contrib = np.log1p(wg[:, None] * (rho[cG[sg], lG[sg], :] - 1.0))
        for t in range(10):
            LL[r, :, t] = np.bincount(qg, weights=contrib[:, t], minlength=Q)
    if stats is not None:
        stats.update(wsum=WS, n50=N50)
    return LL


def stage_evid(X, only=None):
    P, PB = _load_params()
    X.classes()
    labB = X.load('ens_lab_poolB.npz')
    labB['idx'], labB['val'] = labB['idx'][:, :TOPM], labB['val'][:, :TOPM]
    X.guard_lab(labB, 'ens_lab_poolB (as read by evid)', True)
    for s in X.c['sets']:
        if only not in (None, s):
            continue
        lab, q = X.load('idc_lab_%s.npz' % s), X.load('nbq_q_%s.npz' % s)
        lab['idx'], lab['val'] = lab['idx'][:, :TOPM], lab['val'][:, :TOPM]
        X.guard_lab(lab, 'idc_lab_%s (as read by evid)' % s, False)
        guard((q['rows'] == X.poolB).all(), '%s nbq_q_%s: rows are exactly pool B' % (X.name, s))
        p, pn = lab_probs(lab['idx'], lab['val'], P['a'], P['c0'])
        st = {}
        pp = (fit_get() or {}).get('pp')
        if pp:
            Npp, pi0, nconf = pp_tables(X, PB, pp['thr'])
            say('%s evid %s: personal profiles, kappa %g, from %d confident pool-B sides' % (X.name, s, pp['kappa'], nconf))

            def gev(p_, pn_, c_):
                return game_evidence_pp(p_, pn_, lab['idx'], X.plevel, c_, P['rho'], Npp, pi0, pp['kappa'])
        else:
            def gev(p_, pn_, c_):
                return game_evidence_A(p_, pn_, X.plevel[lab['idx']], c_, P['rho'])
        if s == 'test':
            tg = X.tg
            t_cond = np.where(tg['hd'].to_numpy() == 0, 0, np.where((tg['color'] == 'B').to_numpy(), 1, 2))
            gl = gev(p, pn, t_cond[lab['rows'] - X.N])
            qid = q['pid'][0]
            qpos = pd.Series(np.arange(len(qid)), index=qid)
            LLa = np.zeros((len(qid), 10))
            np.add.at(LLa, qpos[tg['question_id'].to_numpy()[lab['rows'] - X.N]].to_numpy(), gl)
            LLb = evidence_B(X, q, labB, PB, st)[0]
            X.save('LL_test.npz', qid=qid, LLa=LLa, LLb=LLb)
        else:
            R = q['n'].shape[0]
            d = X.draws(s, R)
            assert (d['pid'] == q['pid']).all() and (d['n'] == q['n']).all()
            gl = gev(p, pn, X.cond[lab['rows']])
            gidx = np.full(X.N, -1)
            gidx[lab['rows']] = np.arange(len(lab['rows']))
            pos = gidx[d['gids']]
            assert (pos >= 0).all()
            lp = gl[pos]
            LLa = np.empty((R, q['n'].shape[1], 10))
            for r in range(R):
                g0, g1 = d['goff'][r], d['goff'][r + 1]
                LLa[r] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
            LLb = evidence_B(X, q, labB, PB, st)
            X.save('LL_%s.npz' % s, LLa=LLa, LLb=LLb)
        say('%s evid %s (label-free): mean P(nobody) %.3f | share of opponent sides with top p > 0.5: %.3f | B: expected matched sides per question %.2f, confident %.2f' % (
            X.name, s, pn.mean(), (p[:, 0] > 0.5).mean(), st['wsum'].mean(), st['n50'].mean()))


# =============================================================================================== fit stages (config val)
def _need_val(X, stage):
    if X.name != 'val':
        fail('%s exists in config val only: calib and the held-out games of the encoders are outside the gallery there' % stage)
    if not FIT:
        fail('%s needs IDPIPE_FIT=<name> (the fitted numbers go to logs/trials/rank-024-loo-gallery-fpp/fit_<name>.json)' % stage)
    X.need_run()
    X.classes()


def _val_pair(X):
    """(rows, idx, enc score, NB score, position of the true player in the list, covered) of the held-out identity queries."""
    lab = X.load('enc_lab_val.npz')
    nb = np.load(os.path.join(OUT, 'nb_val.npz'))           # s9: NB profiles of run1's classes without these held-out games
    assert (np.sort(nb['rows']) == np.sort(X.val_gids())).all(), 'nb_val.npz does not hold the held-out games of this run'
    idx, nn, nbs = _both(X, lab, dict(rows=nb['rows'], score=nb['score']))
    truth = X.pid[lab['rows']]
    hit = idx == truth[:, None]
    return lab['rows'], idx, nn, nbs, hit.argmax(1), hit.any(1)


def stage_fit_beta(X):
    """rank-020 s10: beta on IDENTITY only (mean log-probability of the true player among the 50 candidates)."""
    _need_val(X, 'fit_beta')
    rows, idx, nn, nbs, pos, cover = _val_pair(X)
    ratio = nn[np.isfinite(nn)].std() / nbs.std()
    say('held-out identity queries %d; true player among the encoder top-%d: %.4f; score sd encoder %.3f NB %.3f' % (
        len(rows), idx.shape[1], cover.mean(), nn[np.isfinite(nn)].std(), nbs.std()))

    def ident(beta):
        s = nn + beta * nbs
        top1 = (s.argmax(1) == pos)[cover].sum() / len(rows)
        best = -np.inf
        for T in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            z = T * s
            z = z - z.max(1, keepdims=True)
            lp = z[np.arange(len(z)), pos] - np.log(np.exp(z).sum(1))
            best = max(best, lp[cover].mean())
        return top1, best

    res = []
    for k in (0.0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.5):
        b = k * ratio
        t1, lp = ident(b)
        res.append((lp, b, k, t1))
        say('  beta %7.4f (= %4.2f x sd ratio): top-1 %.4f  mean log p(true player | candidates) %.4f' % (b, k, t1, lp))
    say('  NB alone inside the candidate list: top-1 %.4f' % ((nbs.argmax(1) == pos)[cover].sum() / len(rows)))
    beta = float(max(res)[1])
    say('beta chosen', beta)
    fit_update(beta=beta, beta_grid=[[float(x) for x in r] for r in res])


def stage_fit_idc(X):
    """rank-020 s15: the calibrated identity model, fitted on IDENTITY only (no rank label)."""
    import torch
    _need_val(X, 'fit_idc')
    F_IN = 0.8
    torch.manual_seed(0)
    rows, idx, nn, nbs, pos, cover = _val_pair(X)
    tr = np.load(os.path.join(X.run, 'train_gids.npy'))
    ngames = np.bincount(X.pid[tr], minlength=len(X.players)).astype(np.float64)
    ex = None
    if EX:
        lab_v = X.load('enc_lab_val.npz')
        assert (lab_v['rows'] == rows).all()
        ex = _ex_for(X, 'val', lab_v)
    phi, psi, valid, norm = _idc_features(idx, nn, nbs, None, ngames, ex)

    def logits(w, v, P, S, V):
        li = (P * w).sum(-1)
        li = torch.where(V, li, torch.full_like(li, -1e9))
        return torch.cat([li, (S * v).sum(-1, keepdim=True)], 1)

    def fit(phi, psi, valid, pos, cover, steps=400):
        N, M, _ = phi.shape
        P, S, V = (torch.as_tensor(x) for x in (phi, psi, valid))
        tgt_in = torch.as_tensor(np.where(cover, pos, M))
        V_out = V.clone()
        V_out[torch.arange(N)[torch.as_tensor(cover)], torch.as_tensor(pos[cover])] = False
        tgt_out = torch.full((N,), M)
        w = torch.zeros(phi.shape[2], dtype=torch.float64, requires_grad=True)
        v = torch.zeros(psi.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, v], lr=0.5, max_iter=steps, tolerance_grad=1e-7, tolerance_change=1e-10, line_search_fn='strong_wolfe')

        def closure():
            opt.zero_grad()
            l_in = torch.nn.functional.cross_entropy(logits(w, v, P, S, V), tgt_in)
            l_out = torch.nn.functional.cross_entropy(logits(w, v, P, S, V_out), tgt_out)
            loss = F_IN * l_in + (1 - F_IN) * l_out + 1e-4 * ((w ** 2).sum() + (v ** 2).sum())
            loss.backward()
            return loss
        opt.step(closure)
        return w.detach(), v.detach()

    def report(w, v, phi, psi, valid, pos, cover, title):
        with torch.no_grad():
            p = torch.softmax(logits(w, v, torch.as_tensor(phi), torch.as_tensor(psi), torch.as_tensor(valid)), 1).numpy()
        M = phi.shape[1]
        tgt = np.where(cover, pos, M)
        top = p[:, :M].argmax(1)
        ptop = p[np.arange(len(p)), top]
        right = cover & (top == pos)
        res = dict(logp=float(np.log(p[np.arange(len(p)), tgt]).mean()), top1=float(right.mean()), mean_top_p=float(ptop.mean()),
                   share_p50=float((ptop > 0.5).mean()), share_p90=float((ptop > 0.9).mean()))
        say('%s: mean log p(truth) %.4f | top-1 %.4f | mean top p %.3f | share top p > 0.5: %.3f, > 0.9: %.3f' % (
            title, res['logp'], res['top1'], res['mean_top_p'], res['share_p50'], res['share_p90']))
        bins = ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01))
        say('   reliability (top p bin: share of queries, accuracy): ' + '  '.join(
            '[%.1f,%.1f) %.3f/%.2f' % (lo, hi, ((ptop >= lo) & (ptop < hi)).mean(),
                                         right[(ptop >= lo) & (ptop < hi)].mean() if ((ptop >= lo) & (ptop < hi)).any() else float('nan')) for lo, hi in bins))
        return res

    half = (np.random.default_rng(0).random(len(X.players)) < 0.5)[X.pid[rows]]
    w, v = fit(phi[half], psi[half], valid[half], pos[half], cover[half])
    say('identity queries %d (true player among the 50 candidates: %.3f); F_IN = %s' % (len(rows), cover.mean(), F_IN))
    rep_ = report(w, v, phi[~half], psi[~half], valid[~half], pos[~half], cover[~half], 'held-out half of the players, true player present')
    w, v = fit(phi, psi, valid, pos, cover)
    names_phi = ['enc', 'nb', 'enc - best enc', 'nb - best nb', 'enc first', 'nb first', 'both first', 'log games']
    names_psi = ['const', 'best enc', 'best nb', 'enc gap 1-2', 'nb gap 1-2', 'agree']
    if EX:
        for n in EX_NAMES:
            names_phi += [n, n + ' - best', n + ' first', n + ' and enc first']
            names_psi += ['best ' + n, n + ' gap 1-2', n + ' agrees with enc']
    say('candidate weights: ' + ', '.join('%s %+.3f' % (n, x) for n, x in zip(names_phi, w.numpy())))
    say('nobody weights:    ' + ', '.join('%s %+.3f' % (n, x) for n, x in zip(names_psi, v.numpy())))
    fit_update(w=w.numpy().tolist(), v=v.numpy().tolist(), norm=norm, f_in=F_IN, idc_heldout_half=rep_, ex=list(EX_NAMES) if EX else [])


def stage_fit_a(X):
    """rank-020 `s5_evidence.py joint idc_sim ref=ens_sim_nbq rmax=8 agrid=idc`: the A softmax (a, c0) on the calibrated
    identity logits, chosen by the CALIB cross-entropy of stack (fitted on dev only) + A on draws 0-7. rho, B stay rank-020's.
    Reads calib labels. Never reads dev or holdout labels."""
    _need_val(X, 'fit_a')
    R = R_NB
    P, PB = _load_params(legacy_a=True)
    rho = P['rho']
    lab = X.load('idc_lab_calib.npz')
    lab['idx'], lab['val'] = lab['idx'][:, :TOPM], lab['val'][:, :TOPM]
    X.guard_lab(lab, 'idc_lab_calib (as read by fit_a)', False)
    d = X.draws('calib', R)
    stc = np.load(os.path.join(OUT, 'stack_dev2calib.npz'))['logp'][:R]
    gidx = np.full(X.N, -1)
    gidx[lab['rows']] = np.arange(len(lab['rows']))
    pos = gidx[d['gids']]
    assert (pos >= 0).all()

    def ce_of(ql):
        ql = ql - np.logaddexp.reduce(ql, 2, keepdims=True)
        return float(-np.take_along_axis(ql, d['label'][:, :, None], 2).mean())

    def LLa_of(a, c0):
        p, pn = lab_probs(lab['idx'], lab['val'], a, c0)
        lp = game_evidence_A(p, pn, X.plevel[lab['idx']], X.cond[lab['rows']], rho)[pos]
        out = np.empty((R, d['n'].shape[1], 10))
        for r in range(R):
            g0, g1 = d['goff'][r], d['goff'][r + 1]
            out[r] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
        return out, pn.mean(), (p[:, 0] > 0.5).mean()

    say('stack alone on calib (draws 0-%d): CE %.4f' % (R - 1, ce_of(stc)))
    best, table = None, []
    for a in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
        for c0 in (-1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.5):
            LLa, pnm, p50 = LLa_of(a, c0)
            v = ce_of(stc + LLa)
            table.append([a, c0, v])
            say('  A: a %.2f c0 %+.1f: mean p_none %.3f share top p > 0.5 %.3f | A alone CE %.4f | stack x A CE %.4f' % (a, c0, pnm, p50, ce_of(LLa), v))
            if best is None or v < best[0]:
                best = (v, a, c0)
    _, A_, C0 = best
    LLa = LLa_of(A_, C0)[0]
    labB = X.load('ens_lab_poolB.npz')
    labB['idx'], labB['val'] = labB['idx'][:, :TOPM], labB['val'][:, :TOPM]
    q = X.load('nbq_q_calib.npz')
    LLb = evidence_B(X, q, labB, PB)[:R]
    ce_ab = ce_of(stc + LLa + LLb)
    say('A chosen: a %s c0 %s | calib CE stack x A %.4f | stack x A x B(rank-020 B on these candidates) %.4f' % (A_, C0, best[0], ce_ab))
    fit_update(a=float(A_), c0=float(C0), a_grid=table, ce_calib_stack=ce_of(stc), ce_calib_stack_A=float(best[0]), ce_calib_stack_A_B=ce_ab)


def stage_fit_pp(X):
    """Trial l2: the shrinkage kappa of the personal pairing profiles, by the CALIB cross-entropy of stack + A (draws 0-7),
    with (a, c0) as fitted by fit_a. Reads calib labels. Never reads dev or holdout labels."""
    _need_val(X, 'fit_pp')
    R = R_NB
    P, PB = _load_params()
    lab = X.load('idc_lab_calib.npz')
    lab['idx'], lab['val'] = lab['idx'][:, :TOPM], lab['val'][:, :TOPM]
    X.guard_lab(lab, 'idc_lab_calib (as read by fit_pp)', False)
    N, pi0, nconf = pp_tables(X, PB)
    n = N.sum((1, 2))[X.gal_player]
    say('personal profiles: %d confident pool-B sides (top p >= %s); known labelled opponents per gallery player: median %.1f, none %.3f' % (
        nconf, PP_THR, np.median(n), (n == 0).mean()))
    d = X.draws('calib', R)
    stc = np.load(os.path.join(OUT, 'stack_dev2calib.npz'))['logp'][:R]
    gidx = np.full(X.N, -1)
    gidx[lab['rows']] = np.arange(len(lab['rows']))
    pos = gidx[d['gids']]
    assert (pos >= 0).all()
    p, pn = lab_probs(lab['idx'], lab['val'], P['a'], P['c0'])

    def ce_of(kappa):
        lp = game_evidence_pp(p, pn, lab['idx'], X.plevel, X.cond[lab['rows']], P['rho'], N, pi0, kappa)[pos]
        ql = np.empty((R, d['n'].shape[1], 10))
        for r in range(R):
            g0, g1 = d['goff'][r], d['goff'][r + 1]
            ql[r] = np.add.reduceat(lp[g0:g1], np.concatenate([[0], np.cumsum(d['n'][r])[:-1]]), axis=0)
        ql = stc + ql
        ql = ql - np.logaddexp.reduce(ql, 2, keepdims=True)
        return float(-np.take_along_axis(ql, d['label'][:, :, None], 2).mean())

    table = []
    for kappa in (1e9, 100.0, 50.0, 30.0, 20.0, 10.0):
        table.append([kappa, ce_of(kappa)])
        say('  kappa %-6g: calib CE stack x A %.4f' % tuple(table[-1]))
    kappa, v = min(table, key=lambda t: t[1])
    say('kappa chosen %g | calib CE stack x A %.4f (without profiles %.4f)' % (kappa, v, table[0][1]))
    fit_update(pp=dict(thr=PP_THR, kappa=float(kappa)), pp_grid=table, ce_calib_stack_A_pp=v)


# =============================================================================================== regression check
def _cmp_lab(a, b, title):
    assert (a['rows'] == b['rows']).all(), title + ': rows differ'
    k = min(a['idx'].shape[1], b['idx'].shape[1])
    same = a['idx'][:, :k] == b['idx'][:, :k]
    fa, fb = np.isfinite(a['val'][:, :k]), np.isfinite(b['val'][:, :k])
    dv = np.abs(np.where(same & fa & fb, a['val'][:, :k].astype(np.float64) - b['val'][:, :k], 0)).max()
    print('CHECK %-34s rows %7d | idx identical: all entries %.6f, whole rows %.6f | max |val diff| where idx equal %.2e | finite pattern equal %s' % (
        title, len(a['rows']), same.mean(), same.all(1).mean(), dv, bool((fa == fb).all())), flush=True)


def stage_check(X):
    L = lambda f: {k: v for k, v in np.load(os.path.join(OUT, f)).items()}  # noqa: E731
    if X.name == 'val':
        for s in ('dev', 'calib'):
            for mine, leg in (('enc', 'nnwc_sim'), ('ens', 'ens_sim'), ('idc', 'idc_sim')):
                a = X.load('%s_lab_%s.npz' % (mine, s), need=False)
                if a is not None:
                    _cmp_lab(a, L('%s_lab_%s.npz' % (leg, s)), '%s_lab_%s vs %s' % (mine, s, leg))
            a = X.load('LL_%s.npz' % s, need=False)
            if a is not None:
                b = L('idc_sim_LL_%s.npz' % s)
                print('CHECK LL_%s vs idc_sim_LL_%s: max |LLa diff| %.3e, max |LLb diff| %.3e' % (
                    s, s, np.abs(a['LLa'] - b['LLa']).max(), np.abs(a['LLb'] - b['LLb']).max()), flush=True)
        for mine, leg in (('enc', 'nnwc_sim'), ('ens', 'ens_sim')):
            a = X.load('%s_lab_poolB.npz' % mine, need=False)
            if a is not None:
                _cmp_lab(a, L('%s_lab_poolB.npz' % leg), '%s_lab_poolB vs %s' % (mine, leg))
    elif X.name == 'all':
        for mine, leg in (('enc', 'nnwc_final'), ('ens', 'ens_final'), ('idc', 'idc_final')):
            a = X.load('%s_lab_test.npz' % mine, need=False)
            if a is not None:
                _cmp_lab(a, L('%s_lab_test.npz' % leg), '%s_lab_test vs %s' % (mine, leg))
        for mine, leg in (('enc', 'nnwc_final'), ('ens', 'ens_final')):
            a = X.load('%s_lab_poolB.npz' % mine, need=False)
            if a is not None:
                _cmp_lab(a, L('%s_lab_poolB.npz' % leg), '%s_lab_poolB vs %s' % (mine, leg))
        a = X.load('LL_test.npz', need=False)
        if a is not None:
            b = L('idc_final_LL_test.npz')
            assert (a['qid'] == b['qid']).all()
            print('CHECK LL_test vs idc_final_LL_test: max |LLa diff| %.3e, max |LLb diff| %.3e' % (
                np.abs(a['LLa'] - b['LLa']).max(), np.abs(a['LLb'] - b['LLb']).max()), flush=True)
    else:
        fail('check exists for val and all only (the leave-out galleries have no rank-020 counterpart)')


def main():
    if len(sys.argv) < 3:
        fail('usage: idpipe.py <cfg>[,<cfg>] <enc|ex|nb|ens|idc|nbq|evid|check|fit_beta|fit_idc|fit_a|fit_pp> [set]')
    names, stage = sys.argv[1].split(','), sys.argv[2]
    only = sys.argv[3] if len(sys.argv) > 3 else None
    for n in names:
        if n not in CFG:
            fail('unknown config %s (have %s)' % (n, ', '.join(CFG)))
    if stage == 'evid' and 'xho' in names and os.environ.get('HOLDOUT_FINAL') != '1':
        fail('evid for xho builds the holdout evidence: holdout is single-use. Set HOLDOUT_FINAL=1 for the one final run.')
    Xs = [Ctx(n) for n in names]
    say('config(s)', names, 'stage', stage, '| pool B', [len(X.poolB) for X in Xs],
        ('| tag %r fit %r runs %s' % (TAG, FIT, [[os.path.basename(r) for r in X.runs] for X in Xs])) if (TAG or FIT or os.environ.get('IDPIPE_RUNS')) else '')
    if stage == 'nb':
        stage_nb(Xs)
    elif stage == 'nbq':
        stage_nbq(Xs)
    elif stage in ('enc', 'ex', 'ens', 'idc', 'evid', 'check'):
        for X in Xs:
            {'enc': stage_enc, 'ex': stage_ex, 'ens': stage_ens, 'idc': stage_idc, 'evid': stage_evid}[stage](X, only) if stage != 'check' else stage_check(X)
    elif stage in ('fit_beta', 'fit_idc', 'fit_a', 'fit_pp'):
        for X in Xs:
            {'fit_beta': stage_fit_beta, 'fit_idc': stage_fit_idc, 'fit_a': stage_fit_a, 'fit_pp': stage_fit_pp}[stage](X)
    else:
        fail('unknown stage %s' % stage)
    say('done')


if __name__ == '__main__':
    main()
