"""Run selected cells of a notebook headlessly, for multi-hour jobs.

The kernel starts in the notebook's own directory, so the tutorial's relative
paths (./training, ./rank-features, ...) work unchanged. Worker-process output
(e.g. the "[w0] ..." extraction progress) goes to this script's console, not
into the notebook. The executed notebook is saved after every cell, so a crash
still leaves the outputs so far.

Usage (from Task2_Project/):
    .venv\\Scripts\\python.exe src\\run_cells.py tutorial\\rank-prediction.ipynb \\
        --cells 1-9 --out runs\\rank-extract.ipynb
    # --set overrides config values right after cell 2, e.g. --set NUM_EPOCHS=1
"""
import argparse
import os
import sys
import time

import nbformat
from nbclient import NotebookClient


class EchoingClient(NotebookClient):
    """Also echoes the kernel's output live, so hours-long cells can be followed in a log."""

    def output(self, outs, msg, display_id, cell_index):
        content = msg.get('content', {})
        if msg['msg_type'] == 'stream':
            print(content.get('text', ''), end='', flush=True)
        elif msg['msg_type'] == 'error':
            print('\n'.join(content.get('traceback', [])), flush=True)
        elif msg['msg_type'] in ('execute_result', 'display_data'):
            print(content.get('data', {}).get('text/plain', ''), flush=True)
        return super().output(outs, msg, display_id, cell_index)


def parse_cells(spec, n):
    picked = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        picked.extend(range(int(a), int(b or a) + 1))
    bad = [i for i in picked if not 0 <= i < n]
    if bad:
        sys.exit(f'cell index out of range (notebook has {n} cells): {bad}')
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('notebook')
    ap.add_argument('--cells', required=True, help='e.g. "1-9" or "1,2,10-18" (0-based, markdown cells are skipped)')
    ap.add_argument('--out', required=True, help='where to save the executed notebook')
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE',
                    help='python assignment inserted right after cell 2 (the config cell)')
    args = ap.parse_args()

    src = nbformat.read(args.notebook, as_version=4)
    picked = [i for i in parse_cells(args.cells, len(src.cells)) if src.cells[i].cell_type == 'code']
    cells = [src.cells[i] for i in picked]
    if args.set:
        if 2 not in picked:
            sys.exit('--set needs cell 2 (the config cell) in --cells')
        override = nbformat.v4.new_code_cell('\n'.join(args.set) + "\nprint('override:', %r)" % args.set)
        cells.insert(picked.index(2) + 1, override)

    nb = nbformat.v4.new_notebook(metadata=src.metadata)
    nb.cells = cells
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    t_start = time.time()

    def on_cell_executed(cell, cell_index, **kwargs):
        nbformat.write(nb, args.out)
        print('[run_cells] cell %d/%d done, %.1f min elapsed'
              % (cell_index + 1, len(nb.cells), (time.time() - t_start) / 60), flush=True)

    client = EchoingClient(nb, timeout=None, kernel_name='python3',
                           resources={'metadata': {'path': os.path.dirname(os.path.abspath(args.notebook))}},
                           on_cell_executed=on_cell_executed)
    print('[run_cells] %s cells %s -> %s' % (args.notebook, args.cells, args.out), flush=True)
    try:
        client.execute()
    finally:
        nbformat.write(nb, args.out)
    print('[run_cells] finished in %.1f min' % ((time.time() - t_start) / 60), flush=True)


if __name__ == '__main__':
    main()
