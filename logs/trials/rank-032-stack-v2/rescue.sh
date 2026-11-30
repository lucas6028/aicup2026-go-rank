#!/usr/bin/env bash
# rank-032: session 2 of the per-move chain sat 3.8 h in Kaggle's queue (pushed 18:47, RUNNING 22:39), so
# chain_d20.sh's 13 h wait ends (07:50) before the session does. If the chain gives up while the kernel is still
# running, this waits for it again (chain_d20.sh wait2: status polling and download only, nothing is pushed) and then
# does what after_chain.sh would have done. If the chain ends by itself, this does nothing. Detached; from Task2_Project.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-032-stack-v2
say() { echo "$(date '+%m-%d %T') $*"; }
until grep -qE "chain done|giving up|did not complete|WARNING" $T/kaggle_chain.log; do sleep 120; done
if grep -q "chain done" $T/kaggle_chain.log; then say "the chain ended by itself: nothing to rescue"; exit 0; fi
if ! grep -q "giving up" $T/kaggle_chain.log; then say "the chain failed for another reason: nothing run"; tail -3 $T/kaggle_chain.log; exit 1; fi
sleep 300
say "chain gave up waiting; waiting again (wait2)"
bash kaggle/permove/chain_d20.sh wait2 > $T/kaggle_chain_wait2.log 2>&1
if ! grep -q "chain done" $T/kaggle_chain_wait2.log || grep -q "WARNING" $T/kaggle_chain_wait2.log; then say "wait2 did not end cleanly: nothing run"; tail -5 $T/kaggle_chain_wait2.log; exit 1; fi
say "chain done (second wait); post_calib"
bash logs/trials/rank-028-permove-d20/post/post_calib.sh permove_d20 data/preds/permove/d20 > $T/post_calib_run.log 2>&1 || { say "post_calib failed"; tail -5 $T/post_calib_run.log; exit 1; }
say "refit v2e"
bash $T/refit2.sh v2e all > $T/refit2_v2e.log 2>&1 || { say "refit failed"; tail -5 $T/refit2_v2e.log; exit 1; }
export CUDA_VISIBLE_DEVICES=""
for s in dev calib; do $PY $T/r32.py v2e e2dp $s 2>&1 | grep -v -i warn | tee $T/read_v2e_e2dp_$s.txt; done
say "after_chain done"
