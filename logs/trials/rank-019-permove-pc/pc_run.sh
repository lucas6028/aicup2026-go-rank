#!/usr/bin/env bash
# rank-019: second permove model on the PC (GTX 1660 Ti) while the Kaggle run (rank-015) trains.
# Same code and objectives as rank-015; 6x96 trunk, fp32, NCHW (the pilot config), seed 1, all HD<=1 training games
# (train_v2 minus the 400 calibration players), 320 train-min; then every own move on dev/holdout/calib full pools
# and test. Aborts after ~11 min if training runs below 1/3 of the pilot's rate (pilot ~630 pos/s -> 210).
#   bash logs/trials/rank-019-permove-pc/pc_run.sh
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-019-permove-pc
OUT=$P/data/preds/permove/pc
LOCK=$P/logs/team/gpu.lock
mkdir -p $OUT
cd $P
until mkdir $LOCK 2>/dev/null; do sleep 20; done
echo "permove | $(date '+%Y-%m-%d %H:%M:%S') | ~19:30 | rank-019 PC second permove model (6x96 fp32, 320 train-min + ~1.9 h all-move inference)" > $LOCK/owner.txt
echo "lock taken $(date)"
release() { rm -f $LOCK/owner.txt; rmdir $LOCK 2>/dev/null; echo "lock released $(date)"; }
trap release EXIT
$PY -X utf8 src/permove/train.py --out $OUT --budget-min 320 --batch 512 --ch 96 --blocks 6 --eval-every-min 20 \
    --ckpt-every-min 30 --mon-positions 32768 --amp 0 --channels-last 0 --use-hd 1 --seed 1 \
    > $T/train_stdout.log 2>&1 &
TP=$!
sleep 660
rate=$(grep -E "step [0-9]+ seen" $OUT/train.log 2>/dev/null | tail -1 | sed -E 's/.*\| ([0-9]+) pos\/s.*/\1/')
if [ -z "$rate" ] || [ "$rate" -lt 210 ]; then
    echo "ABORT: training rate '$rate' pos/s < 210 after 11 min $(date)"
    taskkill //F //T //PID $(cat /proc/$TP/winpid) 2>/dev/null; kill $TP 2>/dev/null
    exit 1
fi
echo "rate check OK: $rate pos/s $(date)"
wait $TP
echo "training exit $? $(date)"
cp -f $OUT/train.log $T/train.log
cp -f $OUT/history.json $OUT/choice.json $T/ 2>/dev/null
USE=$(grep -o '"use": "[a-z.]*"' $OUT/choice.json | sed -E 's/.*"([a-z.]+)"$/\1/')
USE=${USE:-model.pt}
echo "checkpoint for inference: $USE"
for s in dev test calib holdout; do
    $PY -X utf8 src/permove/infer.py --ckpt $OUT/$USE --set $s --pool full --amp 0 --channels-last 0 --use-hd 1 \
        --batch 1024 --out $OUT/feat_$s.npz > $T/infer_$s.log 2>&1
    echo "infer $s exit $? $(date)"
done
echo "PC GPU part done $(date)"
