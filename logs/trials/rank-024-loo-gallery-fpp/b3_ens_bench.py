"""rank-024 b3: direction-B benchmark (b1) for several encoders and their averages (identity only)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'src')); sys.path.insert(0, HERE)
from b1_bbench import OUT, recall_table, owner_index
s = np.load(os.path.join(OUT, 'sets.npz')); m = np.load(os.path.join(OUT, 'meta.npz'))
npos = len(s['pos']); owner_q = owner_index(m['qpid'], s['owner']); same = s['same']
tags = sys.argv[1:]
S = {t: np.load(os.path.join(OUT, 'score_enc%s.npy' % ('' if t == 'run1' else '_' + t))) for t in tags}
nb = np.load(os.path.join(OUT, 'score_nb.npy')); valid = nb > -1e8
nz = np.where(valid, (nb - nb[npos:][valid[npos:]].mean()) / nb[npos:][valid[npos:]].std(), 0.0).astype(np.float32)
F = (1e-3, 1e-4, 1e-5)
print('recall at false-match rates 1e-3 / 1e-4 / 1e-5 per question (all 398 calib players; 30,000 distractors, so 1e-5 is coarse)')
def z(x): return (x - x[npos:].mean()) / x[npos:].std()
import itertools
for k in range(1, len(tags) + 1):
    for c in itertools.combinations(tags, k):
        e = sum(z(S[t]) for t in c) / k
        recall_table(e, owner_q, same, npos, 'enc ' + '+'.join(c), fprs=F)
        ez = z(e)
        recall_table(np.where(valid, ez + 0.25 * nz, -1e9), owner_q, same, npos, '   + 0.25 NB', fprs=F)
