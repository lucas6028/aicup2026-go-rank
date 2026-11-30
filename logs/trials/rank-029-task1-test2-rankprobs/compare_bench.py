"""rank-029: the PC re-runs on Task 2 test subsets (data/t1test2/bench/) against the stored Task 2 test products."""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, '..', '..', '..'))
B = os.path.join(ROOT, 'data', 't1test2', 'bench')
D = os.path.join(ROOT, 'data')


def rows(ref_gid, gid):
    ix = np.searchsorted(ref_gid, gid)
    assert (ref_gid[ix] == gid).all()
    return ix


for name, ref in (('cnn_v2', 'preds/cnn_v2/cnn_v2_test.npz'), ('cnn_v2b', 'preds/cnn_v2b/cnn_v2b_test.npz')):
    a, b = np.load(os.path.join(B, 'preds', name + '_test.npz')), np.load(os.path.join(D, ref))
    ix = rows(b['gid'], a['gid'])
    d = np.abs(a['logp'] - b['logp'][ix])
    e = lambda lp: np.exp(lp) @ np.arange(10)  # noqa: E731
    print('%-8s %d games | max |dlogp| %.4f mean %.5f | argmax equal %.4f | corr(expected level) %.5f' % (
        name, len(a['gid']), d.max(), d.mean(), (a['logp'].argmax(1) == b['logp'][ix].argmax(1)).mean(),
        np.corrcoef(e(a['logp']), e(b['logp'][ix]))[0, 1]))
for name, ref in (('full', 'preds/permove/full/feats/feat_test.npz'), ('full_opp', 'preds/permove/full_opp/feat_test.npz'),
                  ('pc', 'preds/permove/pc/feat_test.npz'), ('pc_opp', 'preds/permove/pc_opp/feat_test.npz')):
    a, b = np.load(os.path.join(B, 'permove', name, 'feat_test.npz')), np.load(os.path.join(D, ref))
    ix = rows(b['gid'], a['gid'])
    fa, fb = a['feat'].astype(np.float64), b['feat'][ix].astype(np.float64)
    rel = np.abs(fa - fb).max() / np.abs(fb).max()
    print('permove %-8s %d games | n_scored equal %s | max |dfeat| %.4g (relative to max |feat| %.2e) | corr of gen sums %.6f' % (
        name, len(a['gid']), (a['n_scored'] == b['n_scored'][ix]).all(), np.abs(fa - fb).max(), rel,
        np.corrcoef(fa[:, :30].ravel(), fb[:, :30].ravel())[0, 1]))
for run in ('sid_all_d20', 'sid_all_w192'):
    a = np.load(os.path.join(B, 'sid', run, 'emb_test_opp.npy')).astype(np.float32)
    b = np.load(os.path.join(D, 'sid', run, 'emb_test_opp.npy'), mmap_mode='r')[:len(a)].astype(np.float32)
    cos = (a * b).sum(1) / np.linalg.norm(a, axis=1) / np.linalg.norm(b, axis=1)
    print('sid %-12s %d sides | cosine to stored min %.5f mean %.6f' % (run, len(a), cos.min(), cos.mean()))
