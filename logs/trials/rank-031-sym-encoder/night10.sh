#!/usr/bin/env bash
# rank-031 section 21: is the symmetry fine-tune saturated? A second round of 5 epochs on the 10 x 192 validation-
# gallery member (from sid_val_w192_sym), then fit r31s5 = (sid_val_d20_sym, sid_val_w192_sym2) and the calib
# comparison in C7's form. PC GPU about 3.3 h. Detached; from Task2_Project.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
say() { echo "$(date '+%m-%d %T') $*"; }
bash $T/member2.sh val sid_val_w192_sym2 sid_val_w192_sym || { say "member failed"; exit 1; }
bash $T/run_gate.sh r31s5 sid_val_d20_sym,sid_val_w192_sym2 2>&1 | tee $T/r31s5_gate_run.txt
for pair in "e2dp+r31s2 e2dp+r31s5" "r31s2 r31s5"; do
  CUDA_VISIBLE_DEVICES="" $PY $T/score_cmp.py $pair 2 2>&1 | grep -v -i warn
done | tee $T/r31s5_calib_cmp.txt
say "night10 done"
