#!/usr/bin/env bash
# rank-015 / amendment A6 lever 2: frozen rank-015 Kaggle 10x128 weights (model.pt, chosen by the checkpoint rule)
# score the OPPONENT's moves (non-target colour; planes relative to the mover) on the PC GPU: dev core, holdout core,
# the canonical calib pool (data/humansl/calib_pool.csv), and the 10k test games; rank-015's unchanged "both"
# calibrator is applied (no fit); dev is scored once (both, sumlogp, info only); coverage checked. Holdout not scored.
#   bash logs/trials/rank-015-permove/opp_run.sh [amp] [channels_last]
set -u
AMP=${1:-0}
CL=${2:-0}
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-015-permove
CK=$P/data/preds/permove/full/run/model.pt
OUT=$P/data/preds/permove/full_opp
LOCK=$P/logs/team/gpu.lock
mkdir -p $OUT
cd $P
until mkdir $LOCK 2>/dev/null; do sleep 20; done
echo "permove | $(date '+%Y-%m-%d %H:%M:%S') | ~$(date -d '+120 min' '+%H:%M') | A6 lever 2: rank-015 10x128 opponent-move inference (dev/holdout core, calib_pool, test)" > $LOCK/owner.txt
echo "lock taken $(date)"
release() { rm -f $LOCK/owner.txt; rmdir $LOCK 2>/dev/null; echo "lock released $(date)"; }
trap release EXIT
run() {  # set pool out
    $PY -X utf8 src/permove/infer.py --ckpt $CK --set $1 --pool $2 --opponent 1 --amp $AMP --channels-last $CL \
        --use-hd 1 --batch 1024 --out $OUT/$3 > $T/opp_infer_$3.log 2>&1
    echo "infer $3 exit $? $(date)"
}
run dev core feat_dev.npz
run test full feat_test.npz
run $P/data/preds/permove/pc_opp/calib_pool_gids.txt full feat_calib.npz
run holdout core feat_holdout.npz
release
trap - EXIT
$PY -X utf8 src/permove/calib.py --feat-dir $OUT --out-dir $P/data/preds/permove --sets dev,holdout,test,calib \
    --tag permove_opp --apply-json $P/data/preds/permove/permove_calibration.json --score-variants both \
    > $T/opp_calib_score.log 2>&1
echo "calib apply exit $? $(date)"
$PY -X utf8 src/permove/check_outputs.py --tag permove_opp --opp 1 > $T/opp_check_outputs.log 2>&1
echo "check exit $? $(date)"
cat $T/opp_calib_score.log $T/opp_check_outputs.log
echo "A6 done $(date)"
