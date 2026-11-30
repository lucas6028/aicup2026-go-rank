#!/usr/bin/env bash
# rank-015 PC pilot (GTX 1660 Ti) under logs/team/gpu.lock. Run from anywhere:
#   bash logs/trials/rank-015-permove/pilot.sh
# Waits for the lock, takes it, runs bench (fp16 vs fp32) + 28 min training (200k training games) + inference on
# the calibration core pool and the dev core pool (30 own moves per game), then releases the lock.
# Calibration/scoring (CPU) is run afterwards with src/permove/calib.py.
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-015-permove
OUT=$P/data/preds/permove/pilot
LOCK=$P/logs/team/gpu.lock
mkdir -p $OUT
cd $P
until mkdir $LOCK 2>/dev/null; do sleep 20; done
echo "permove | $(date '+%Y-%m-%d %H:%M:%S') | $(date -d '+60 min' '+%H:%M:%S') | rank-015 pilot (bench + 28 min train + calib/dev inference)" > $LOCK/owner.txt
echo "lock taken $(date)"
release() { rm -f $LOCK/owner.txt; rmdir $LOCK 2>/dev/null; echo "lock released $(date)"; }
trap release EXIT
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv
$PY -X utf8 src/permove/bench.py --sizes 6x96,10x128 --batch 512 --steps 10 > $T/pilot_bench.log 2>&1
AMP=$(grep 'AMP_CHOICE 10x128' $T/pilot_bench.log | awk '{print $3}')
AMP=${AMP:-0}
echo "amp $AMP (1 = fp16 autocast, 0 = fp32), chosen by the bench"
$PY -X utf8 src/permove/train.py --out $OUT --budget-min 28 --max-train-games 200000 --batch 512 --ch 128 \
    --blocks 10 --eval-every-min 4 --ckpt-every-min 60 --amp $AMP --use-hd 1 > $T/pilot_train_stdout.log 2>&1
cp $OUT/train.log $T/pilot_train.log
$PY -X utf8 src/permove/infer.py --ckpt $OUT/model.pt --set calib --pool core --moves-per-game 30 --amp $AMP --use-hd 1 \
    --out $OUT/feat_calib.npz > $T/pilot_infer_calib.log 2>&1
$PY -X utf8 src/permove/infer.py --ckpt $OUT/model.pt --set dev --pool core --moves-per-game 30 --amp $AMP --use-hd 1 \
    --out $OUT/feat_dev.npz > $T/pilot_infer_dev.log 2>&1
nvidia-smi --query-gpu=name,clocks.sm,clocks.max.sm,power.draw,temperature.gpu --format=csv
echo "pilot GPU part done $(date)"
