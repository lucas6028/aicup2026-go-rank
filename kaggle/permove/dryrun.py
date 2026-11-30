"""rank-015: run the generated Kaggle kernel locally on CPU with a tiny config, to catch path/argument bugs before
spending GPU quota. Builds a fake /kaggle/input (code dataset + hardlinked packed arrays) in a temp folder.
    python -X utf8 kaggle/permove/dryrun.py [--gpu]
    python -X utf8 kaggle/permove/dryrun.py --infer     # the rescue kernel, from the last train dry run's run/
    python -X utf8 kaggle/permove/dryrun.py --chain [--gpu]   # rank-028: chain1 (1 of 2 train-min), chain2, checks
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent.parent
PY = sys.executable
PACKED = ['train_moves.npy', 'train_cap.npy', 'train_games.csv', 'test_moves.npy', 'test_cap.npy', 'test_games.csv']
TINY = ['--train-args=--batch 32 --ch 32 --blocks 2 --pch 16 --eval-every-min 0.3 --mon-positions 256 '
        '--max-train-games 3000 --ckpt-every-min 0.5', '--infer-args=--max-games 40 --moves-per-game 3']


def fake_input(stage, inp):
    shutil.copytree(stage / 'aicup2026-go-permove-src', inp / 'aicup2026-go-permove-src')
    (inp / 'aicup2026-go-packed').mkdir(parents=True)
    for f in PACKED:
        os.link(PROJ / 'data' / f, inp / 'aicup2026-go-packed' / f)


def infer_dryrun():
    """--infer: run the inference-only (rescue) kernel on CPU, from the run/ folder a previous dry run left."""
    root = Path(tempfile.gettempdir()) / 'aicup2026-go-permove-dryrun'
    prev = root / 'working' / 'run'
    assert (prev / 'model.pt').exists(), 'run a train dry run first'
    r2 = Path(tempfile.gettempdir()) / 'aicup2026-go-permove-dryrun-infer'
    if r2.exists():
        shutil.rmtree(r2)
    subprocess.run([PY, '-X', 'utf8', str(HERE / 'build.py'), '--mode', 'infer', '--stage-root', str(r2 / 'stage'),
                    '--kernel-dir', str(r2 / 'kernel'), '--slug', 'aicup2026-go-permove-dryrun-infer',
                    '--infer-args=--max-games 40 --moves-per-game 3'], check=True)
    inp = r2 / 'input'
    fake_input(r2 / 'stage', inp)
    shutil.copytree(prev, inp / 'aicup2026-go-permove-train' / 'run')      # the training kernel's output
    env = dict(os.environ, PM_INPUT=str(inp), PM_PROJ=str(r2 / 'proj'), PM_WORKING=str(r2 / 'working'),
               CUDA_VISIBLE_DEVICES='')
    (r2 / 'working').mkdir()
    r = subprocess.run([PY, '-X', 'utf8', str(r2 / 'kernel' / 'aicup2026-go-permove-dryrun-infer.py')], env=env)
    print('infer dry run exit', r.returncode)
    for p in sorted((r2 / 'working').rglob('*')):
        if p.is_file():
            print('  %-40s %8.2f MB' % (p.relative_to(r2 / 'working'), p.stat().st_size / 1e6))
    sys.exit(r.returncode)


def chain_checks(w1, w2, max_games):
    """The acceptance checks of the chained dry run; returns the number of failures."""
    import numpy as np
    sys.path.insert(0, str(PROJ / 'src' / 'permove'))
    from data import load_test_table, load_train_table, paths
    from infer import set_gids
    bad = 0

    def check(name, ok, detail):
        nonlocal bad
        bad += not ok
        print('CHECK %-34s %s  %s' % (name, 'PASS' if ok else 'FAIL', detail), flush=True)

    s1 = json.loads((w1 / 'run' / 'session.json').read_text())
    s2 = json.loads((w2 / 'run' / 'session.json').read_text())
    log2 = (w2 / 'run' / 'train.log').read_text(encoding='utf-8')
    for ln in (w1 / 'run' / 'train.log').read_text(encoding='utf-8').splitlines():
        if 'session stop' in ln or 'session-stop eval' in ln:
            print('  s1 |', ln)
    for ln in log2.splitlines():
        if re.search(r'resumed|eval step|final eval|checkpoint choice|session stop|WARNING', ln):
            print('  s2 |', ln)
    m = re.search(r'resumed \S+: step (\d+), seen (\d+), train-min ([\d.]+), sessions done (\d+); lr now (\S+) '
                  r'\(last lr of the previous session (\S+)\)', log2)
    check('session 1 stopped incomplete', s1['complete'] is False and not (w1 / 'run' / 'choice.json').exists(),
          'complete %s, choice.json %s' % (s1['complete'], (w1 / 'run' / 'choice.json').exists()))
    check('resume step == saved step', bool(m) and int(m.group(1)) == s1['step'] and int(m.group(2)) == s1['seen'],
          'saved step %d seen %d | resumed %s' % (s1['step'], s1['seen'], m.groups()[:2] if m else None))
    check('train_min continues', bool(m) and abs(float(m.group(3)) - s1['train_min']) < 1e-3
          and s2['train_min'] > s1['train_min'] + 0.5,
          'saved %.4f | resumed %s | session-2 end %.4f' % (s1['train_min'], m.group(3) if m else None,
                                                             s2['train_min']))
    lr0 = float(m.group(5)) if m else float('nan')
    check('LR continuous (< 1 %)', abs(lr0 / s1['lr_last'] - 1) < 0.01,
          'session-1 last lr %.6e | session-2 first lr %.6e | ratio %.5f' % (s1['lr_last'], lr0, lr0 / s1['lr_last']))
    check('final LR ~1 % of peak', s2['complete'] and 0.0095 <= s2['lr_last'] / s2['lr_peak'] <= 0.0120,
          'complete %s, last lr %.3e = %.4f of peak' % (s2['complete'], s2['lr_last'], s2['lr_last'] / s2['lr_peak']))
    hist = json.loads((w2 / 'run' / 'history.json').read_text())
    tm = [h['train_min'] for h in hist]
    check('history spans both sessions', all(b > a for a, b in zip(tm, tm[1:])) and tm[0] < s1['train_min'] < tm[-1],
          '%d evals, train_min %s' % (len(tm), [round(t, 3) for t in tm]))
    check('choice.json only after session 2', (w2 / 'run' / 'choice.json').exists(),
          (w2 / 'run' / 'choice.json').read_text().replace('\n', ' ') if (w2 / 'run' / 'choice.json').exists() else '')
    P = paths(str(PROJ))
    g = load_train_table(P['data'])
    tg = load_test_table(P['data']).gid.to_numpy()
    pool = PROJ / 'data' / 'preds' / 'permove' / 'pc_opp' / 'calib_pool_gids.txt'
    pre = lambda s, p: set_gids(s, str(PROJ), P['data'], P['trial'], p, g)[:max_games]  # noqa: E731
    pairs = [('dev', 'dev', 'core'), ('holdout', 'holdout', 'core'), ('calib', str(pool), 'full')]
    check('full prefixes != core / pool ones', all(not np.array_equal(pre(s, 'full'), pre(o, p)) for s, o, p in pairs),
          'first %d gids differ for dev full/core, holdout full/core, calib full/pool file: the checks below can '
          'tell a swapped --pool or --set' % max_games)
    want = {('feats', 'dev'): ('dev', 'full'), ('feats', 'test'): None, ('feats', 'holdout'): ('holdout', 'full'),
            ('feats', 'calib'): ('calib', 'full'), ('feats_opp', 'dev'): ('dev', 'core'), ('feats_opp', 'test'): None,
            ('feats_opp', 'calib'): (str(pool), 'full'), ('feats_opp', 'holdout'): ('holdout', 'core')}
    for (d, s), sp in want.items():
        f = w2 / d / ('feat_%s.npz' % s)
        if not f.exists():
            check('%s/%s' % (d, f.name), False, 'missing')
            continue
        z = np.load(f)
        exp = tg[:max_games] if sp is None else pre(*sp)
        check('%s/%s' % (d, f.name), np.array_equal(z['gid'], exp) and int(z['opponent']) == (d == 'feats_opp'),
              '%d gids == first %d of %s (pool %s), opponent %d' % (
                  len(z['gid']), max_games, 'test' if sp is None else Path(sp[0]).name, 'all' if sp is None else sp[1],
                  int(z['opponent'])))
    return bad


def chain_dryrun():
    """--chain: chain1 (stop at 1.0 of a 2.0-train-min schedule) then chain2 resuming it, on CPU; then the checks."""
    root = Path(tempfile.gettempdir()) / 'aicup2026-go-permove-dryrun-chain'
    if root.exists():
        shutil.rmtree(root)
    common = ['--schedule-min', '2.0', '--guard-h', '1.0', '--infer-min-est', '5'] + TINY
    env0 = dict(os.environ, CUDA_VISIBLE_DEVICES='0' if '--gpu' in sys.argv else '')   # --gpu: bench + its reuse
    for k, mode, extra in [(1, 'chain1', ['--train-min', '1.0']),
                           (2, 'chain2', ['--ckpt-kernel', 'aicup2026-go-permove-dryrun-s1'])]:
        slug = 'aicup2026-go-permove-dryrun-s%d' % k
        subprocess.run([PY, '-X', 'utf8', str(HERE / 'build.py'), '--mode', mode, '--stage-root', str(root / 'stage'),
                        '--kernel-dir', str(root / ('kernel%d' % k)), '--slug', slug] + extra + common, check=True)
        inp = root / ('input%d' % k)
        fake_input(root / 'stage', inp)
        if k == 2:                                   # session 1's /kaggle/working, mounted as a kernel source
            shutil.copytree(root / 'working1', inp / 'aicup2026-go-permove-dryrun-s1')
        (root / ('working%d' % k)).mkdir()
        env = dict(env0, PM_INPUT=str(inp), PM_PROJ=str(root / ('proj%d' % k)), PM_WORKING=str(root / ('working%d' % k)))
        r = subprocess.run([PY, '-X', 'utf8', str(root / ('kernel%d' % k) / (slug + '.py'))], env=env)
        print('chain dry run session %d exit %d' % (k, r.returncode), flush=True)
        if r.returncode:
            sys.exit(r.returncode)
    bad = chain_checks(root / 'working1', root / 'working2', 40)
    print('chain dry run: %d check(s) failed' % bad)
    sys.exit(1 if bad else 0)


def main():
    if '--infer' in sys.argv:
        return infer_dryrun()
    if '--chain' in sys.argv:
        return chain_dryrun()
    gpu = '--gpu' in sys.argv                     # single-GPU path (bench parsing, precision flags); else CPU
    root = Path(tempfile.gettempdir()) / 'aicup2026-go-permove-dryrun'
    if root.exists():
        shutil.rmtree(root)
    stage = root / 'stage'
    kdir = root / 'kernel'
    subprocess.run([PY, '-X', 'utf8', str(HERE / 'build.py'), '--train-min', '1.0', '--guard-h', '1.0',
                    '--infer-min-est', '5', '--infer-positions', '20000', '--stage-root', str(stage), '--kernel-dir', str(kdir),
                    '--slug', 'aicup2026-go-permove-dryrun'] + TINY, check=True)
    inp = root / 'input'
    fake_input(stage, inp)
    env = dict(os.environ, PM_INPUT=str(inp), PM_PROJ=str(root / 'proj'), PM_WORKING=str(root / 'working'),
               CUDA_VISIBLE_DEVICES='0' if gpu else '')
    (root / 'working').mkdir()
    r = subprocess.run([PY, '-X', 'utf8', str(kdir / 'aicup2026-go-permove-dryrun.py')], env=env)
    print('dry run exit', r.returncode)
    for p in sorted((root / 'working').rglob('*')):
        if p.is_file():
            print('  %-40s %8.2f MB' % (p.relative_to(root / 'working'), p.stat().st_size / 1e6))
    sys.exit(r.returncode)


if __name__ == '__main__':
    main()
