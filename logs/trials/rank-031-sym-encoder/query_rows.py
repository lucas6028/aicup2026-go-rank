"""rank-031: the training-table rows whose OPPONENT side is a query of a config (label-free game lists).

    query_rows.py <cfg>     -> data/oppid/<cfg>/query_rows.npy     (val: calib pool + dev draws; xdev: dev; xho: holdout)

Used to re-embed just these sides with 8 symmetries (infer_sym.py --syms 8 --opp-rows ... --update). No label is read.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, '..', '..', '..', 'src')))
import idpipe  # noqa: E402

cfg = sys.argv[1]
X = idpipe.Ctx(cfg)
rows = np.unique(np.concatenate([X.query_rows(s) for s in X.c['sets'] if s != 'test']))
assert (rows < X.N).all() and not X.gal_player[X.pid[rows]].any()
p = os.path.join(X.dir, 'query_rows.npy')
np.save(p, rows)
print('%s: %d query rows -> %s' % (cfg, len(rows), p))
