#!/usr/bin/env bash
# rank-032: when the per-move chain is done, build the 20 x 128 member files (rank-028 post_calib.sh, no dev label),
# refit the stack as variant v2e (frozen list + the new per-move member; v2d failed, notes 5d) and do its ONE
# pre-registered read (r32.py v2e e2dp dev|calib; notes sections 4, 4b, 4c). Detached; run from Task2_Project.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-032-stack-v2
say() { echo "$(date '+%m-%d %T') $*"; }
until grep -qE "chain done|did not complete|stopping before|giving up|push failed|WARNING" $T/kaggle_chain.log; do sleep 120; done
if ! grep -q "chain done" $T/kaggle_chain.log || grep -q "WARNING" $T/kaggle_chain.log; then say "chain did not end cleanly: nothing run"; tail -5 $T/kaggle_chain.log; exit 1; fi
say "chain done; post_calib"
bash logs/trials/rank-028-permove-d20/post/post_calib.sh permove_d20 data/preds/permove/d20 > $T/post_calib_run.log 2>&1 || { say "post_calib failed"; tail -5 $T/post_calib_run.log; exit 1; }
grep -c "ALL OK" $T/post_calib_run.log
say "refit v2e"
bash $T/refit2.sh v2e all > $T/refit2_v2e.log 2>&1 || { say "refit failed"; tail -5 $T/refit2_v2e.log; exit 1; }
export CUDA_VISIBLE_DEVICES=""
for s in dev calib; do $PY $T/r32.py v2e e2dp $s 2>&1 | grep -v -i warn | tee $T/read_v2e_e2dp_$s.txt; done
say "after_chain done"
