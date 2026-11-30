"""rank-028 post: backward-compatibility check of stacker.py --out-tag (nothing is fitted, read or written).

    python -X utf8 logs/trials/rank-028-permove-d20/post/check_outtag.py

Without --out-tag, devcv_paths() must give exactly the names of the rank-017 code (formula copied from git HEAD
before the change) and those names are files that already exist; with a tag both names gain the suffix __<tag>.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'src'))
import stacker as st  # noqa: E402

FULL = ['cnn', 'humansl', 'engine8', 'permove', 'permove_opp', 'hand', 'spread8']


def old_paths(sources, variant, drop=None):
    """stacker.py devcv before rank-028 (partial: lines 570-572, oof: lines 621, 639-640 of HEAD de2118c)."""
    cfg0 = '%s|%s%s' % (variant, '+'.join(sources), ('|-' + ',-'.join(drop)) if drop else '')
    part = os.path.join(st.STACK, 'partial_%s.npz' % cfg0.replace('|', '__').replace('+', '-').replace(',', '').replace(':', '_'))
    tag = cfg0.replace('|', '__').replace('+', '-').replace(',', '').replace(':', '_')
    return part, os.path.join(st.STACK, 'oof_%s.npz' % tag)


ok = True
assert st.OUT_TAG == ''
for src, var, drop in ((FULL, 'ord_tau', None), (FULL, 'ord_tau', ['hand:hd1']), (FULL, 'lr_tau', None),
                       (['cnn_pilot', 'permove_pilot', 'hand'], 'lr_tau', ['hand'])):
    new, old = st.devcv_paths(src, var, drop), old_paths(src, var, drop)
    same = new == old
    ok &= same
    print('no tag  %-8s drop=%-12s same as HEAD: %s | oof exists: %s | %s' % (
        var, drop, same, os.path.exists(new[1]), os.path.relpath(new[1], st.ROOT)))
p0, o0 = st.devcv_paths(FULL, 'ord_tau')
ok &= os.path.basename(o0) == 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'
ok &= os.path.basename(p0) == 'partial_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'
st.OUT_TAG = 'd20dry'
p1, o1 = st.devcv_paths(FULL, 'ord_tau')
print('tag d20dry -> %s | %s' % (os.path.basename(p1), os.path.basename(o1)))
ok &= p1 == p0[:-4] + '__d20dry.npz' and o1 == o0[:-4] + '__d20dry.npz'
print('BACKWARD COMPATIBLE: %s' % ok)
sys.exit(0 if ok else 1)
