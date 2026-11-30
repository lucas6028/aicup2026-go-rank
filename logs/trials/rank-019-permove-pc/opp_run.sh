#!/usr/bin/env bash
# rank-019 / amendment A5: frozen rank-019 weights score the OPPONENT's moves (non-target colour; planes relative to
# the mover) on dev core, holdout core, the canonical calib pool (data/humansl/calib_pool.csv) and the 10k test
# games; then the unchanged rank-019 "both" calibrator is applied (no new fit), dev is scored once (both,
# sumlogp), coverage is checked. Holdout is written, never scored.   bash logs/trials/rank-019-permove-pc/opp_run.sh
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-019-permove-pc
CK=$P/data/preds/permove/pc/model.pt
OUT=$P/data/preds/permove/pc_opp
LOCK=$P/logs/team/gpu.lock
cd $P
until mkdir $LOCK 2>/dev/null; do sleep 20; done
echo "permove | $(date '+%Y-%m-%d %H:%M:%S') | $(date -d '+60 min' '+%H:%M:%S') | A5: rank-019 opponent-move inference (dev/holdout core, calib_pool, test)" > $LOCK/owner.txt
echo "lock taken $(date)"
release() { rm -f $LOCK/owner.txt; rmdir $LOCK 2>/dev/null; echo "lock released $(date)"; }
trap release EXIT
run() {  # set pool out
    $PY -X utf8 src/permove/infer.py --ckpt $CK --set $1 --pool $2 --opponent 1 --amp 0 --channels-last 0 --use-hd 1 \
        --batch 1024 --out $OUT/$3 > $T/opp_infer_$3.log 2>&1
    echo "infer $3 exit $? $(date)"
}
run dev core feat_dev.npz
run test full feat_test.npz
run $OUT/calib_pool_gids.txt full feat_calib.npz
run holdout core feat_holdout.npz
release
trap - EXIT
$PY -X utf8 src/permove/calib.py --feat-dir $OUT --out-dir $P/data/preds/permove --sets dev,holdout,test,calib \
    --tag permove_pc_opp --apply-json $P/data/preds/permove/permove_pc_calibration.json --score-variants both \
    > $T/opp_calib_score.log 2>&1
echo "calib apply exit $? $(date)"
$PY -X utf8 src/permove/check_outputs.py --tag permove_pc_opp --opp 1 > $T/opp_check_outputs.log 2>&1
echo "check exit $? $(date)"
cat $T/opp_calib_score.log $T/opp_check_outputs.log
echo "A5 done $(date)"
