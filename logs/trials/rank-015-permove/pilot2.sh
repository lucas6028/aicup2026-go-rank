#!/usr/bin/env bash
# rank-015 PC pilot, second attempt (the first stopped after the bench: NHWC made training ~4x slower in fp32 on
# the 1660 Ti, see profile_step.log). Runs under the gpu.lock that permove already holds (taken 09:42 by
# pilot.sh), releases it at the end. 6x96 trunk, fp32, NCHW, 24 min training on 200k HD<=1 training games,
# HD plane on; inference on the calibration core pool and the dev core pool at 30 own moves per game.
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-015-permove
OUT=$P/data/preds/permove/pilot
LOCK=$P/logs/team/gpu.lock
cd $P
grep -q '^permove' $LOCK/owner.txt || { echo "lock not held by permove"; exit 1; }
release() { rm -f $LOCK/owner.txt; rmdir $LOCK 2>/dev/null; echo "lock released $(date)"; }
trap release EXIT
rm -f $OUT/train.log $OUT/model.pt $OUT/history.json
echo "start $(date)"
$PY -X utf8 src/permove/train.py --out $OUT --budget-min 24 --max-train-games 200000 --batch 512 --ch 96 \
    --blocks 6 --eval-every-min 4 --ckpt-every-min 60 --amp 0 --channels-last 0 --use-hd 1 \
    > $T/pilot_train_stdout.log 2>&1
cp $OUT/train.log $T/pilot_train.log
$PY -X utf8 src/permove/infer.py --ckpt $OUT/model.pt --set calib --pool core --moves-per-game 30 --amp 0 \
    --use-hd 1 --out $OUT/feat_calib.npz > $T/pilot_infer_calib.log 2>&1
$PY -X utf8 src/permove/infer.py --ckpt $OUT/model.pt --set dev --pool core --moves-per-game 30 --amp 0 \
    --use-hd 1 --out $OUT/feat_dev.npz > $T/pilot_infer_dev.log 2>&1
echo "pilot GPU part done $(date)"
