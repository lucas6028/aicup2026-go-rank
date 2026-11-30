"""rank-031: job lists (kaggle/r24/push.py format) for fine-tuning base encoders with train_sym.py on 2 x T4.

    python -X utf8 kaggle/r31/make_jobs.py <member: d20|w192> [--epochs 5] [--soft]      -> kaggle/r31/jobs_<member>_{A,B}.json

Session A: GPU 0 = val gallery, GPU 1 = leave-dev-out.   Session B: GPU 0 = all players, GPU 1 = leave-holdout-out.
Each job: train_sym.py --init <base>/best.pth with the base run's own seed / split seed / crop / architecture (read
from its checkpoint), then infer_sym.py (one pass; test sides for the all-players member only).
Needs the private dataset aicup2026-go-r31-base (kaggle/r31/push_base.py). Push with
    python -X utf8 kaggle/r24/push.py kaggle/r31/jobs_<member>_A.json "<msg>" --kernel aicup2026-go-r31-a
Nothing is pushed by this script.
"""
import json
import sys
from pathlib import Path

import torch

T2 = Path(__file__).resolve().parent.parent.parent
member = sys.argv[1]
epochs = sys.argv[sys.argv.index('--epochs') + 1] if '--epochs' in sys.argv else '5'
soft = '--soft' in sys.argv
MODE = {'val': [], 'xdev': ['--exclude-parts', 'dev'], 'xho': ['--exclude-parts', 'holdout'], 'all': ['--all-players']}


def job(cfg):
    base = 'sid_%s_%s' % (cfg, member)
    ck = torch.load(T2 / 'data' / 'sid' / base / 'best.pth', map_location='cpu', weights_only=False)
    a, c = ck['args'], ck['cfg']
    out = '{W}/%s_sym%s' % (base, 'st' if soft else '')
    cmd = ['src/sid/train_sym.py', '--out', out, '--init', 'data/sid/%s/best.pth' % base, '--ch', str(c['ch']), '--blocks', str(c['blocks']),
           '--seed', str(a['seed']), '--split-seed', str(a['split_seed']), '--crop', str(a['crop']), '--epochs', epochs, '--lr', '3e-4'] + MODE[cfg]
    if soft:
        cmd += ['--soft', 'data/oppid/%s/teacher_e2dp.npz' % cfg]
    sets = 'train_own,train_opp' + (',test_own,test_opp' if cfg == 'all' else '')
    return [cmd, ['src/sid/infer_sym.py', '--run', out, '--syms', '1', '--sets', sets]]


for name, (c0, c1) in (('A', ('val', 'xdev')), ('B', ('all', 'xho'))):
    spec = {'jobs': {'0': job(c0), '1': job(c1)}, 'delete': ['last.pth'],
            'datasets': ['haoping6028/aicup2026-go-r31-base'],
            'inputs': [{'marker': 'data__SL__sid__SL__sid_val_d20__SL__classes.txt', 'to': '.'}]}
    if soft:
        spec['files'] = ['data/oppid/%s/teacher_e2dp.npz' % c for c in (c0, c1)]
    p = Path(__file__).resolve().parent / ('jobs_%s%s_%s.json' % (member, '_st' if soft else '', name))
    p.write_text(json.dumps(spec, indent=1))
    print('wrote', p.name)
    for g, cmds in spec['jobs'].items():
        print('  GPU', g, ' '.join(cmds[0]))
