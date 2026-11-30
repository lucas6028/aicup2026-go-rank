"""rank-032: source and member lists of the stack variants (the frozen L1 stack plus new inputs).

    python -X utf8 logs/trials/rank-032-stack-v2/spec.py <variant>      # line 1: sources, line 2: devcv config, then --member flags

    v2a   + cnn_opp                       (rank-013 CNNs read from the opponent side)
    v2b   + cnn_opp + humansl_opp         (rank-014 opponent-side humanSL run)
    v2c   + cnn_opp + humansl_opp + the 20 x 128 per-move model as third member of permove and permove_opp (rank-028)
    v2d   + humansl_opp only              v2e   + the 20 x 128 per-move member only (the variant of rank-028 itself)
    v2f   + humansl_opp + the 20 x 128 per-move member
Everything else (variant ord_tau, folds, lambda selection, the frozen members) is the frozen stack.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

FROZEN = os.path.join(st.STACK, 'final_l1_ord_tau_full_20261110.npz')
BASE = ['cnn', 'humansl', 'engine8', 'permove', 'permove_opp', 'hand', 'spread8']
D20 = {'permove': 'data/preds/permove/permove_d20_{split}.npz', 'permove_opp': 'data/preds/permove/permove_d20_opp_{split}.npz'}
VARIANTS = {
    'v2a': dict(add=['cnn_opp'], members={}),
    'v2b': dict(add=['cnn_opp', 'humansl_opp'], members={}),
    'v2c': dict(add=['cnn_opp', 'humansl_opp'], members=D20),
    'v2d': dict(add=['humansl_opp'], members={}),
    'v2e': dict(add=[], members=D20),
    'v2f': dict(add=['humansl_opp'], members=D20),      # added 2026-11-20 08:20 (notes.md section 4b), before humansl_opp existed
}
AFTER = {'cnn_opp': 'cnn', 'humansl_opp': 'humansl'}
DEFAULTS = {s: list(v['members']) for s, v in st.SOURCES.items() if 'members' in v}      # before any --member


def sources(v):
    add = VARIANTS[v]['add']
    out = []
    for s in BASE:
        out.append(s)
        out += [a for a in add if AFTER[a] == s]
    return out


def cfg(v):
    return 'ord_tau__' + '-'.join(sources(v))


def member_lists(v):
    mem = json.loads(str(np.load(FROZEN, allow_pickle=False)['members']))
    for a in VARIANTS[v]['add']:
        if a in DEFAULTS:
            mem[a] = list(DEFAULTS[a])
    for s, tmpl in VARIANTS[v]['members'].items():
        assert tmpl not in mem[s]
        mem[s] = mem[s] + [tmpl]
    return mem


def check_files(v):
    miss = []
    for s, lst in member_lists(v).items():
        miss += [t.format(split=sp) for t in lst for sp in st.FREEZE_SPLITS if not os.path.exists(os.path.join(st.ROOT, t.format(split=sp)))]
    for a in VARIANTS[v]['add']:
        if a not in DEFAULTS:
            miss += [f for sp in st.FREEZE_SPLITS for f in st.source_files(a, sp) if not os.path.exists(f)]
    return miss


def apply(v):
    """Set the member lists of stacker to the variant's (what the in-process scripts use)."""
    mem = member_lists(v)
    for s, lst in mem.items():
        st.SOURCES[s]['members'] = list(lst)
    return mem


def flags(v):
    out = []
    for s, lst in member_lists(v).items():
        base = DEFAULTS[s]
        assert lst[:len(base)] == base, (s, base, lst)
        out += ['--member=%s=%s' % (s, m) for m in lst[len(base):]]
    return out


if __name__ == '__main__':
    v = sys.argv[1]
    miss = check_files(v)
    if miss:
        raise SystemExit('REFUSED: files missing for %s: %s' % (v, miss[:6]))
    print(','.join(sources(v)))
    print(cfg(v))
    print('\n'.join(flags(v)))
