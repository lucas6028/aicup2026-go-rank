"""Build today's 3 leaderboard preview candidates (leader 21:45, user's request). Test only: no dev score, no holdout.
Run from Task2_Project/:  python -X utf8 logs/trials/rank-017-stacker/build_preview.py [C1|C2|C3 ...]
Models are frozen as data/stack/final_preview-20261109_<id>.npz; CSVs go to logs/trials/rank-017-stacker/candidates/."""
import hashlib
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

OUT = os.path.join(st.TRIAL, 'candidates')
os.makedirs(OUT, exist_ok=True)
PERMOVE = ['data/preds/permove/permove_{split}.npz', 'data/preds/permove/permove_pc_{split}.npz']
PERMOVE_OPP = ['data/preds/permove/permove_pc_opp_{split}.npz', 'data/preds/permove/permove_opp_{split}.npz']
CANDS = {
    'C1': ('cnn', 'nofit_pool', ['cnn']),
    'C2': ('stack-noopp', 'ord_tau', ['cnn', 'humansl', 'engine', 'permove', 'hand']),
    'C3': ('stack-full', 'ord_tau', ['cnn', 'humansl', 'engine', 'permove', 'permove_opp', 'hand']),
}


def build(cid):
    name, variant, sources = CANDS[cid]
    st.SOURCES['permove']['members'] = list(PERMOVE)
    st.SOURCES['permove_opp']['members'] = list(PERMOVE_OPP)
    tag = 'preview-20261109_%s_%s' % (cid, name)
    model = st.final(sources, variant, tag, write_test=False)
    p = st.write_candidate(model, '%s_%s' % (cid, name), out_dir=OUT, qlogp_tag=tag)
    print('%s -> %s sha256 %s' % (cid, p, hashlib.sha256(open(p, 'rb').read()).hexdigest()), flush=True)


def check():
    sub = pd.read_csv(st.SAMPLE_SUB)
    files = {cid: os.path.join(OUT, 'candidate_%s_%s.csv' % (cid, CANDS[cid][0])) for cid in CANDS}
    preds = {}
    for cid, f in files.items():
        c = pd.read_csv(f)
        assert len(c) == 800 and (c.question_id.to_numpy() == sub.question_id.to_numpy()).all(), cid
        assert set(c.pred_rank) <= set(st.LEVELS), cid
        for sp in ('pub', 'pri'):
            cnt = c[c.question_id.str.startswith(sp)].pred_rank.value_counts()
            assert len(cnt) == 10 and (cnt == 40).all(), (cid, sp, cnt.to_dict())
        preds[cid] = c.pred_rank.to_numpy()
        print('%s OK: 800 rows, sample order, labels in the 10 levels, 40 per level in public and private; sha256 %s'
              % (os.path.relpath(f, st.ROOT), hashlib.sha256(open(f, 'rb').read()).hexdigest()))
    for a, b in (('C1', 'C2'), ('C2', 'C3'), ('C1', 'C3')):
        print('agreement %s/%s: %.3f (%d of 800 identical)' % (a, b, (preds[a] == preds[b]).mean(), (preds[a] == preds[b]).sum()))


if __name__ == '__main__':
    for cid in (sys.argv[1:] or list(CANDS)):
        if cid == 'check':
            check()
        else:
            build(cid)
