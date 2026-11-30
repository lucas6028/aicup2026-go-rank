"""Step 25: guard for the in-place update of the run1 embedding files by the holdout run.

run_holdout.sh writes the embeddings of the holdout games into data/sid/run1/emb_train_{own,opp}.npy (rows that
were all zero before). This prints a SHA-256 over every OTHER row of each file, before and after the update, so
that the log shows the rows behind the dev read were not changed. Label-free.

    s25_emb_guard.py <run dir> <rows npy>
"""
import sys, os, hashlib
import numpy as np
RUN, ROWS = sys.argv[1], sys.argv[2]
hold = np.load(ROWS).astype(np.int64)
for side in ('own', 'opp'):
    a = np.load(os.path.join(RUN, f'emb_train_{side}.npy'), mmap_mode='r')
    keep = np.ones(len(a), bool); keep[hold] = False
    h = hashlib.sha256()
    for s in range(0, len(a), 50000):
        h.update(np.ascontiguousarray(a[s:s + 50000][keep[s:s + 50000]]).tobytes())
    nz = int((np.asarray(a[hold], np.float32) != 0).any(1).sum())
    print(f'emb_train_{side}: sha256 of the {int(keep.sum())} rows outside the holdout pool {h.hexdigest()} | holdout-pool rows non-zero: {nz} of {len(hold)}')
