"""Build the two Kaggle kernels for the rank-prediction track from the tutorial notebook.

    rank-extract/  CPU kernel: downloads the training set from GitHub, runs the tutorial's
                   feature-extraction cells, renames the shards *.tar.gz -> *.wds
    rank-train/    T4 kernel: trains on rank-extract's output with the baseline settings

The tutorial cells are copied verbatim; Kaggle-specific changes are separate, clearly
marked cells plus two small, asserted text substitutions. Shards are renamed because
Kaggle unpacks *.tar.gz files it stores; webdataset reads gzip shards regardless of
the file extension.

Run from Task2_Project/:  .venv\\Scripts\\python.exe kaggle\\build_rank_kernels.py
Then push with:              cd kaggle && uvx kaggle kernels push -p rank-extract
"""
import json
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent
TUTORIAL_NB = ROOT.parent / 'tutorial' / 'rank-prediction.ipynb'
USER = 'haoping6028'
SRC_DATASET = f'{USER}/aicup2026-go-src'

SETUP = '''# Kaggle 設定：安裝 tutorial 需要的套件，並把 aicup2026-go-src（utils.py 等）加進 import 路徑
import os, subprocess, sys, time
from pathlib import Path

RUN_T0 = time.time()
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'webdataset==1.0.2', 'sgfmill==1.1.1'], check=True)
SRC = next(Path('/kaggle/input').rglob('rank_workers.py')).parent
sys.path.insert(0, str(SRC))
os.chdir('/kaggle/working')
print('src:', SRC, '| cpus:', os.cpu_count())
'''

DOWNLOAD = '''# 從 GitHub release 下載官方訓練集（分段平行下載，並核對 SHA-256），解壓到 /tmp
import hashlib, tarfile, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = 'https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.0/aicup2026_go_training.tar.xz'
SIZE = 224515476
SHA256 = '959ebc602b9638d665cb063a6269e0d5aef73956b77913e725763eb335ced94b'
ARCHIVE = Path('/tmp/aicup2026_go_training.tar.xz')
PARTS = 16


def fetch(i):
    start = i * SIZE // PARTS
    end = (i + 1) * SIZE // PARTS - 1
    for attempt in range(5):
        try:
            req = urllib.request.Request(URL, headers={'Range': f'bytes={start}-{end}'})
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if len(data) == end - start + 1:
                return data
        except Exception as e:
            print('part', i, 'attempt', attempt, e)
        time.sleep(5)
    raise RuntimeError(f'part {i} failed')


t = time.time()
with ThreadPoolExecutor(PARTS) as ex:
    blob = b''.join(ex.map(fetch, range(PARTS)))
assert hashlib.sha256(blob).hexdigest() == SHA256, 'checksum mismatch'
ARCHIVE.write_bytes(blob)
del blob
print('downloaded %.0f MB in %.0f s, checksum OK' % (SIZE / 1e6, time.time() - t))

with tarfile.open(ARCHIVE) as tf:
    tf.extractall('/tmp', members=[m for m in tf.getmembers() if not Path(m.name).name.startswith('._')],
                  filter='data')
print(sorted(os.listdir('/tmp/training')))
'''

EXTRACT_OVERRIDES = '''# Kaggle 覆寫：資料在 /tmp，特徵寫進 /kaggle/working（成為這個 kernel 的輸出）
TRAIN_DIR = '/tmp/training'
FEAT_DIR = '/kaggle/working/rank-features'
NPROC = os.cpu_count()
print('TRAIN_DIR', TRAIN_DIR, '| FEAT_DIR', FEAT_DIR, '| NPROC', NPROC)
'''

FINALIZE = '''# Kaggle 收尾：*.tar.gz 改名成 *.wds（Kaggle 會自動解開 .tar.gz，webdataset 不看副檔名），
# 再數一次驗證集筆數寫進 manifest.json，訓練 kernel 的 pick_workers 會用到
import json, tarfile

for p in Path(FEAT_DIR).rglob('*.tar.gz'):
    p.rename(p.with_name(p.name[:-len('.tar.gz')] + '.wds'))

val_samples = 0
for p in sorted(Path(FEAT_DIR, 'val').glob('*.wds')):
    with tarfile.open(p, 'r|gz') as tf:
        val_samples += sum(1 for m in tf if m.name.endswith('.features.npy'))
manifest = {
    'val_samples': val_samples,
    'val_rows_in': len(df_val),
    'train_rows_in': len(df_train),
    'train_shards': len(list(Path(FEAT_DIR, 'train').glob('*.wds'))),
    'val_shards': len(list(Path(FEAT_DIR, 'val').glob('*.wds'))),
}
Path(FEAT_DIR, 'manifest.json').write_text(json.dumps(manifest, indent=1))
print(manifest)
print('總耗時 %.1f 分' % ((time.time() - RUN_T0) / 60))
'''

TRAIN_SETUP_EXTRA = '''# 找到 rank-extract kernel 的輸出（特徵分片與 manifest.json）
import json
FEAT = next(Path('/kaggle/input').rglob('val-w0-000000.wds')).parent.parent
MANIFEST = json.loads((FEAT / 'manifest.json').read_text())
print('features:', FEAT, MANIFEST)
'''

TRAIN_OVERRIDES = '''# Kaggle 覆寫：用 baseline 的 BATCH_SIZE=256（T4 有 15 GB），checkpoint 存進 /kaggle/working
FEAT_DIR = str(FEAT)
CKPT_DIR = '/kaggle/working/rank-trained-models'
os.makedirs(CKPT_DIR, exist_ok=True)
BATCH_SIZE = 256
VAL_SIZE = MANIFEST['val_samples']
TIME_BUDGET_H = 11.0      # Kaggle GPU 工作階段上限 12 小時，留 1 小時餘裕
print('FEAT_DIR', FEAT_DIR, '| BATCH_SIZE', BATCH_SIZE, '| VAL_SIZE', VAL_SIZE,
      '| epochs', NUM_EPOCHS, '| budget %.1f h' % TIME_BUDGET_H)
'''

TIME_GUARD = '''    torch.save(model.state_dict(), f'{CKPT_DIR}/epoch_%d.pth' % (epoch + 1))
    pd.DataFrame(history).to_csv(f'{CKPT_DIR}/history.csv', index=False)
    # Kaggle：下一個 epoch 可能超過工作階段上限時就停，保住已存的 checkpoint
    if time.time() - RUN_T0 + 1.15 * (time.time() - t0) > TIME_BUDGET_H * 3600:
        print('時間預算快用完，在第 %d 個 epoch 後停止' % (epoch + 1), flush=True)
        break
'''

LIST_OUTPUTS = '''for p in sorted(Path(CKPT_DIR).iterdir()):
    print('%-20s %8.1f MB' % (p.name, p.stat().st_size / 1e6))
print('總耗時 %.1f 小時' % ((time.time() - RUN_T0) / 3600))
'''


def code(src):
    return nbformat.v4.new_code_cell(src)


def md(src):
    return nbformat.v4.new_markdown_cell(src)


def replace_once(text, old, new):
    assert text.count(old) == 1, f'expected exactly one {old!r}'
    return text.replace(old, new)


def write_kernel(folder, slug, cells, gpu, sources):
    out = ROOT / folder
    out.mkdir(exist_ok=True)
    nb = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python'}})
    nbformat.write(nb, out / f'{slug}.ipynb')
    meta = {
        'id': f'{USER}/{slug}', 'title': slug, 'code_file': f'{slug}.ipynb',
        'language': 'python', 'kernel_type': 'notebook', 'is_private': True,
        'enable_gpu': gpu, 'enable_tpu': False, 'enable_internet': True,
        'keywords': [], 'dataset_sources': [SRC_DATASET], 'kernel_sources': sources,
        'competition_sources': [], 'model_sources': []}
    if gpu:
        meta['machine_shape'] = 'NvidiaTeslaT4'
    (out / 'kernel-metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    print('wrote', out)


def main():
    t = nbformat.read(TUTORIAL_NB, as_version=4).cells
    header = ('# {}\n\nGenerated by `kaggle/build_rank_kernels.py` from the Windows-ported '
              '`tutorial/rank-prediction.ipynb`. Tutorial cells are verbatim; '
              'cells starting with "# Kaggle" are additions.')

    write_kernel('rank-extract', 'aicup2026-go-rank-extract', [
        md(header.format('Rank features (CPU)')), code(SETUP), code(DOWNLOAD),
        t[1], t[2], code(EXTRACT_OVERRIDES),
        t[3], t[4], t[5], t[6], t[7], t[8], t[9],
        code(FINALIZE),
    ], gpu=False, sources=[])

    loader = code(replace_once(replace_once(t[12].source, "train/*.tar.gz", "train/*.wds"),
                               "val/*.tar.gz", "val/*.wds"))
    train = code(replace_once(
        t[16].source,
        "    torch.save(model.state_dict(), f'{CKPT_DIR}/epoch_%d.pth' % (epoch + 1))\n",
        TIME_GUARD))
    write_kernel('rank-train', 'aicup2026-go-rank-train', [
        md(header.format('Rank training (T4, baseline settings)')), code(SETUP + '\n' + TRAIN_SETUP_EXTRA),
        t[1], t[2], code(TRAIN_OVERRIDES),
        t[10], t[11], loader, t[13], t[14], t[15], train, t[17], t[18],
        code(LIST_OUTPUTS),
    ], gpu=True, sources=[f'{USER}/aicup2026-go-rank-extract'])


if __name__ == '__main__':
    main()
