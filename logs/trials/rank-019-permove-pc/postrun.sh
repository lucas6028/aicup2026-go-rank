#!/usr/bin/env bash
# rank-019: after pc_run.sh. Calibrates on the calibration players, writes data/preds/permove/permove_pc_*.npz (A3),
# scores DEV ONLY (+ curve, pre-registered), checks coverage.   bash logs/trials/rank-019-permove-pc/postrun.sh
set -eu
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-019-permove-pc
FEAT=$P/data/preds/permove/pc
cd $P
$PY -X utf8 src/permove/calib.py --feat-dir $FEAT --out-dir $P/data/preds/permove --sets dev,holdout,test,calib \
    --R 100 --tag permove_pc --curve 1 > $T/calib_score.log 2>&1
$PY -X utf8 src/permove/check_outputs.py --tag permove_pc > $T/check_outputs.log 2>&1 || true
cat $T/calib_score.log $T/check_outputs.log
