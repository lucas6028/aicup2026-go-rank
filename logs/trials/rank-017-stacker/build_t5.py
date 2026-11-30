"""Leader 21:42 (user's request): 5 public-LB candidates t1..t5 (upload order; the LB keeps the LAST upload).
Test only: no dev score, no holdout. t1/t3/t5 reuse the frozen preview fits C1/C2/C3 (same sources, same fit (c));
t2 and t4 are fitted here. All: ord_tau fit (c) on dev + calib (t1: no fit), balanced 40/level per split.
Run from Task2_Project/ after build_preview.py:  python -X utf8 logs/trials/rank-017-stacker/build_t5.py"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

OUT = os.path.join(st.TRIAL, 'candidates_2026-11-09')
os.makedirs(OUT, exist_ok=True)
PERMOVE = ['data/preds/permove/permove_{split}.npz', 'data/preds/permove/permove_pc_{split}.npz']
PERMOVE_OPP = ['data/preds/permove/permove_pc_opp_{split}.npz', 'data/preds/permove/permove_opp_{split}.npz']
P = 'preview-20261109_'
T = [  # tag, sources, variant, model to reuse (None = fit here), dev-CV reference
    ('t1_cnn', ['cnn'], 'nofit_pool', P + 'C1_cnn', '0.5943 ± 0.0107 (#19, no-fit = cnn direct)'),
    ('t2_cnn_hsl_hand', ['cnn', 'humansl', 'hand'], 'ord_tau', None, '0.6191 ± 0.0100 (#17)'),
    ('t3_noopp', ['cnn', 'humansl', 'engine', 'permove', 'hand'], 'ord_tau', P + 'C2_stack-noopp', '0.6490 ± 0.0098 (#22)'),
    ('t4_full_nohand', ['cnn', 'humansl', 'engine', 'permove', 'permove_opp'], 'ord_tau', None,
     'none yet (stage-F "minus hand" ablation pending)'),
    ('t5_full', ['cnn', 'humansl', 'engine', 'permove', 'permove_opp', 'hand'], 'ord_tau', P + 'C3_stack-full',
     '0.6772 ± 0.0090 (#25)'),
]


def main():
    st.SOURCES['permove']['members'] = list(PERMOVE)
    st.SOURCES['permove_opp']['members'] = list(PERMOVE_OPP)
    sub = pd.read_csv(st.SAMPLE_SUB)
    header = open(st.SAMPLE_SUB, encoding='utf-8').readline().strip()
    rows = []
    for tag, sources, variant, reuse, dev in T:
        model = os.path.join(st.STACK, 'final_%s.npz' % (reuse or P + tag))
        if reuse is None and not os.path.exists(model):
            model = st.final(sources, variant, P + tag, write_test=False)
        z = np.load(model)
        assert [str(s) for s in z['sources']] == [s for s in sources if variant != 'nofit_pool' or
                                                 st.SOURCES[s]['kind'] == 'logp'], (tag, z['sources'])
        p = st.write_candidate(model, tag, out_dir=OUT, qlogp_tag=P + tag)
        c = pd.read_csv(p)
        assert open(p, encoding='utf-8').readline().strip() == header
        assert len(c) == 800 and (c.question_id.to_numpy() == sub.question_id.to_numpy()).all()
        assert c.notna().all().all() and set(c.pred_rank) <= set(st.LEVELS)
        for sp in ('pub', 'pri'):
            cnt = c[c.question_id.str.startswith(sp)].pred_rank.value_counts()
            assert len(cnt) == 10 and (cnt == 40).all(), (tag, sp)
        mem = json.loads(str(z['members'])) if 'members' in z.files else {}
        rows.append(dict(tag=tag, file=os.path.relpath(p, st.ROOT), sources='+'.join(sources),
                         members=json.dumps(mem), fit='none (no-fit meanlogp)' if variant == 'nofit_pool' else
                         'ord_tau fit (c) dev+calib, %d rows / %d players' % (int(z['n_fit_rows']), int(z['n_fit_players'])),
                         model=os.path.relpath(model, st.ROOT),
                         **{'lambda': '-' if variant == 'nofit_pool' else '%g' % float(z['lam']),
                            'alpha': '-' if variant == 'nofit_pool' else '%.3f' % float(z['alpha'])},
                         sha256=hashlib.sha256(open(p, 'rb').read()).hexdigest(), dev_cv=dev,
                         note=('reuses the frozen preview fit %s: exactly the A7 config (fit (c), ord_tau, balanced '
                               '40/level per split, permove_opp = 2-member A3 average)' % reuse) if reuse else
                         'fitted here: A7 config (fit (c), ord_tau, balanced 40/level per split, A3 forms)'))
        print('%s ok' % tag, flush=True)
    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(OUT, 'manifest.csv'), index=False)
    pr = {r['tag']: pd.read_csv(os.path.join(st.ROOT, r['file'])).pred_rank.to_numpy() for r in rows}
    print(m[['tag', 'lambda', 'alpha', 'sha256', 'dev_cv']].to_string(index=False))
    tags = [r['tag'] for r in rows]
    for i in range(len(tags) - 1):
        a, b = tags[i], tags[i + 1]
        print('agreement %s/%s: %.3f' % (a, b, (pr[a] == pr[b]).mean()))
    print('agreement t1_cnn/t5_full: %.3f' % (pr['t1_cnn'] == pr['t5_full']).mean())


if __name__ == '__main__':
    main()
