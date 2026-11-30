# Leader's independent check of LB candidate CSVs (A7). Usage: python verify_candidates.py <csv> [<csv> ...]
# Checks: header and question order equal sample_submission_rank.csv, 800 rows, valid labels, no NaN,
# exactly 40 per level within public and within private. Prints SHA-256, the per-split counts and the
# pairwise agreement between candidates (a sanity check that the ladder differs where expected).
import sys, hashlib, itertools
import pandas as pd

SAMPLE = r'C:\Users\ttsh1\code\ai-cup\ai-cup-go\data\aicup2026-go-dataset\test_2\tests\sample_submission_rank.csv'
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']

sample = pd.read_csv(SAMPLE)
ok_all, preds = True, {}
for path in sys.argv[1:]:
    raw = open(path, 'rb').read()
    df = pd.read_csv(path)
    errs = []
    if list(df.columns) != list(sample.columns):
        errs.append('header %s != %s' % (list(df.columns), list(sample.columns)))
    if len(df) != 800:
        errs.append('rows %d != 800' % len(df))
    if not df.iloc[:, 0].equals(sample.iloc[:, 0]):
        errs.append('question_id order differs from sample')
    lab = df.iloc[:, 1]
    if lab.isna().any():
        errs.append('NaN labels')
    bad = set(lab.dropna()) - set(LEVELS)
    if bad:
        errs.append('invalid labels %s' % sorted(bad))
    split = df.iloc[:, 0].str[:3]
    for s in sorted(split.unique()):
        vc = lab[split == s].value_counts().reindex(LEVELS, fill_value=0)
        if not (vc == 40).all():
            errs.append('%s counts %s' % (s, vc.to_dict()))
    preds[path] = lab.to_numpy()
    print('%s  sha256 %s  %s' % (path.split('\\')[-1].split('/')[-1], hashlib.sha256(raw).hexdigest()[:16],
                                 'OK' if not errs else 'FAIL: ' + '; '.join(errs)))
    ok_all &= not errs
for a, b in itertools.combinations(preds, 2):
    print('agree %-28s vs %-28s %.3f' % (a.split('\\')[-1].split('/')[-1], b.split('\\')[-1].split('/')[-1],
                                         (preds[a] == preds[b]).mean()))
print('ALL OK' if ok_all else 'SOME FAILED')
