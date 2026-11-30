#!/usr/bin/env bash
# rank-015: after the Kaggle run. Downloads the kernel output, calibrates on the calibration players, writes the
# contract files data/preds/permove/permove_{dev,holdout,test,calib}.npz, scores DEV ONLY (+ curve), checks coverage.
#   bash logs/trials/rank-015-permove/postrun.sh [kernel-slug]
set -eu
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-015-permove
SLUG=${1:-aicup2026-go-permove-train}
OUT=$P/data/preds/permove/full
mkdir -p $OUT
cd $OUT
uvx --with six kaggle kernels output haoping6028/$SLUG -p . > $T/kaggle_output_download.log 2>&1
ls -la $OUT $OUT/feats $OUT/run >> $T/kaggle_output_download.log 2>&1 || true
cp -f $OUT/$SLUG.log $T/kaggle_kernel.log 2>/dev/null || true
for f in run/train.log run/history.json run/choice.json bench.log scaling_decision.txt infer_gpu0.log infer_gpu1.log; do
    [ -f $OUT/$f ] && cp -f $OUT/$f $T/kaggle_$(basename $f)
done
cd $P
$PY -X utf8 src/permove/calib.py --feat-dir $OUT/feats --out-dir $P/data/preds/permove --sets dev,holdout,test,calib \
    --R 100 --tag permove --curve 1 > $T/full_calib_score.log 2>&1
$PY -X utf8 src/permove/check_outputs.py --tag permove > $T/full_check_outputs.log 2>&1 || true
cat $T/full_calib_score.log $T/full_check_outputs.log
