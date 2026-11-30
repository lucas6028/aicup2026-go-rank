# Scratch t7 (label-free): do the personal profiles make direction A agree better with the stack on TEST as they do on DEV?
# The stack reads the player's own moves, direction A reads who his opponents are: independent views of the same level.
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
import oppid, stacker
tagA, tagB = sys.argv[1], sys.argv[2]
lv = np.arange(10)
def norm(x): return x - np.logaddexp.reduce(x, -1, keepdims=True)
def stats(name, st, A0, A1, pub=None):
    st, A0, A1 = norm(st), norm(A0), norm(A1)
    ms = (np.exp(st) * lv).sum(-1)
    out = []
    for A in (A0, A1):
        ma = (np.exp(A) * lv).sum(-1)
        strong = np.exp(A).max(-1) > 0.3                      # questions where direction A says something
        xent = -(np.exp(st) * A).sum(-1)                      # cross-entropy of A's posterior against the stack's
        out.append((np.corrcoef(ms[strong], ma[strong])[0, 1], (np.abs(ms - ma)[strong] > 2.5).mean(), xent.mean(), strong.mean(), np.abs(ms - ma).mean()))
    d = A1 - A0
    moved = (np.abs(d - d.mean(-1, keepdims=True)).max(-1) > 0.5).mean()
    print('%-14s plain: corr %.3f, >2.5 apart %.3f, xent(stack, A) %.4f, |level gap| %.3f || with profiles: corr %.3f, >2.5 apart %.3f, xent %.4f, |level gap| %.3f | A strong on %.2f | questions the profiles move by > 0.5 nat: %.2f' % (
        name, out[0][0], out[0][1], out[0][2], out[0][4], out[1][0], out[1][1], out[1][2], out[1][4], out[1][3], moved))
# dev (leave-dev-out gallery), draws 0-7; the stack is the out-of-fold stage-F prediction. No label is read.
st = np.load(os.path.join(stacker.STACK, 'oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz'))['oof'][:8]
a0, a1 = np.load('data/oppid/xdev/LL_dev_%s.npz' % tagA)['LLa'][:8], np.load('data/oppid/xdev/LL_dev_%s.npz' % tagB)['LLa'][:8]
stats('dev', st.reshape(-1, 10), a0.reshape(-1, 10), a1.reshape(-1, 10))
z = np.load(os.path.join(oppid.DATA, 'oppid', 'idc_final_qlogp_test_20261111_idc_allgal.npz'))
qid, stt = z['qid'], z['stack']
t0, t1 = np.load('data/oppid/all/LL_test_%s.npz' % tagA), np.load('data/oppid/all/LL_test_%s.npz' % tagB)
ix0, ix1 = pd.Index(t0['qid']).get_indexer(qid), pd.Index(t1['qid']).get_indexer(qid)
A0, A1 = t0['LLa'][ix0], t1['LLa'][ix1]
pub = np.array([str(q).startswith('pub') for q in qid])
stats('test', stt, A0, A1)
stats('test public', stt[pub], A0[pub], A1[pub])
stats('test private', stt[~pub], A0[~pub], A1[~pub])
# size-matched: dev draws have the same mix of question sizes as test by construction
