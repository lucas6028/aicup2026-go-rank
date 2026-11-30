"""rank-028 post: the stack's member lists = the FROZEN L1 model's lists (read from its 'members' JSON) with MEMBER
appended to permove and MEMBER_opp appended to permove_opp (A3 equal-weight average, the new model last).

    python -X utf8 logs/trials/rank-028-permove-d20/post/members.py MEMBER      # prints the stacker --member flags

Refuses a MEMBER that is already a frozen member and a MEMBER whose 8 contract files are not all present.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

FROZEN = os.path.join(st.STACK, 'final_l1_ord_tau_full_20261110.npz')
SOURCES = ['cnn', 'humansl', 'engine8', 'permove', 'permove_opp', 'hand', 'spread8']
FROZEN_MEMBERS = ('permove', 'permove_opp', 'permove_pc', 'permove_pc_opp')


def frozen_lists():
    return json.loads(str(np.load(FROZEN, allow_pickle=False)['members']))


def member_files(member):
    """{source: template} of the new member's own- and opponent-move files."""
    return {'permove': 'data/preds/permove/%s_{split}.npz' % member,
            'permove_opp': 'data/preds/permove/%s_opp_{split}.npz' % member}


def member_lists(member):
    if member in FROZEN_MEMBERS or member.endswith('_opp') or not member.replace('_', '').isalnum():
        raise SystemExit('REFUSED: member %r (frozen member, ends in _opp, or not [a-z0-9_])' % member)
    mem = frozen_lists()
    for s, tmpl in member_files(member).items():
        if tmpl in mem[s]:
            raise SystemExit('REFUSED: %s is already a member of %s' % (tmpl, s))
        mem[s] = mem[s] + [tmpl]
        miss = [tmpl.format(split=sp) for sp in st.FREEZE_SPLITS
                if not os.path.exists(os.path.join(st.ROOT, tmpl.format(split=sp)))]
        if miss:
            raise SystemExit('REFUSED: member files missing: %s (run post_calib.sh first)' % miss)
    return mem


def apply(member):
    """Set stacker's SOURCES members to the 3-member lists (what build_final.py uses)."""
    mem = member_lists(member)
    for s, lst in mem.items():
        st.SOURCES[s]['members'] = list(lst)
    return mem


def flags(member):
    """stacker.py --member flags giving exactly member_lists(member): --member only appends to the defaults."""
    out = []
    for s, lst in member_lists(member).items():
        base = st.SOURCES[s]['members']
        assert lst[:len(base)] == base, (s, base, lst)
        out += ['--member=%s=%s' % (s, m) for m in lst[len(base):]]
    return out


if __name__ == '__main__':
    print('\n'.join(flags(sys.argv[1])))
