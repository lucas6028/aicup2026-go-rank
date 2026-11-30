"""Upload the tutorial's .py modules as the private Kaggle dataset haoping6028/aicup2026-go-src.

Kaggle kernels import utils.py, network.py and the worker modules from this dataset.
The files are copied from tutorial/ into a temporary folder, so the repo
keeps a single copy of each module.

Run from Task2_Project/:  .venv\\Scripts\\python.exe kaggle\\push_src.py "what changed"
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TUTORIAL = ROOT.parent / 'tutorial'
DATASET_ID = 'haoping6028/aicup2026-go-src'
MODULES = ['utils.py', 'network.py', 'rank_workers.py', 'rank_infer.py']


def main():
    message = sys.argv[1] if len(sys.argv) > 1 else 'update modules'
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / 'aicup2026-go-src'
        stage.mkdir()
        for name in MODULES:
            shutil.copy(TUTORIAL / name, stage / name)
        (stage / 'dataset-metadata.json').write_text(json.dumps(
            {'title': 'aicup2026-go-src', 'id': DATASET_ID, 'licenses': [{'name': 'CC0-1.0'}]}, indent=2))
        # The Kaggle CLI breaks on upload paths containing a separator, so pass a bare folder name.
        subprocess.run(['uvx', 'kaggle', 'datasets', 'version', '-p', stage.name, '-m', message],
                       cwd=tmp, check=True)


if __name__ == '__main__':
    main()
