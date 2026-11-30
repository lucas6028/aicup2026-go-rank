"""Regenerate the 'Dev evaluations' table at the end of notes.md from dev_evals.tsv (run from Task2_Project/)."""
import os

import pandas as pd

D = os.path.dirname(os.path.abspath(__file__))
t = pd.read_csv(os.path.join(D, 'dev_evals.tsv'), sep='\t', dtype=str).fillna('')
notes = open(os.path.join(D, 'notes.md'), encoding='utf-8').read()
head = '| # | time | stage | fit | config | sources | balanced ± SE | expscore ± SE | argmax | lambda / alpha | note |'
i = notes.index(head)
rows = [head, '|---|---|---|---|---|---|---|---|---|---|---|']
for k, r in t.iterrows():
    v, _, rest = r.config.partition('|')
    src, _, drop = rest.partition('|')
    note = r.note + ('; retired by S1' if v == 'lr_plain' else '')
    if r.get('curve', ''):
        note += '; curve ' + r.curve
    rows.append('| %d | %s | %s | %s | %s%s | %s | %s ± %s | %s ± %s | %s | %s / %s | %s |' % (
        k + 1, r.time, r.stage, r.fit, v, (' ' + drop) if drop else '', src, r.balanced, r.bal_se, r.expscore, r.exp_se,
        r['argmax'], r['lam'], r['alpha'], note.strip('; ')))
open(os.path.join(D, 'notes.md'), 'w', encoding='utf-8').write(notes[:i] + '\n'.join(rows) + '\n')
print('%d rows' % len(t))
