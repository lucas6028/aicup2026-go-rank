#!/usr/bin/env bash
# rank-031 section 17: pilot of the level-consistent self-training teacher on the 10 x 192 validation-gallery member.
# Train (PC GPU, about 3.5 h), fit like r31s2 with the new member in place of sid_val_w192_sym (tag r31s4), calib gate.
# Stops after the gate. Run from Task2_Project, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
say() { echo "$(date '+%m-%d %T') $*"; }
bash $T/member2.sh val sid_val_w192_st sid_val_w192 --soft data/oppid/val/teacher_e2dp.npz || { say "member failed"; exit 1; }
bash $T/run_gate.sh r31s4 sid_val_d20_sym,sid_val_w192_st 2>&1 | tee $T/r31s4_gate_run.txt
for pair in "e2dp+r31s2 e2dp+r31s4" "r31s2 r31s4" "e2dp e2dp+r31s4"; do
  CUDA_VISIBLE_DEVICES="" $PY $T/score_cmp.py $pair 2 2>&1 | grep -v -i warn
done | tee $T/r31s4_calib_cmp.txt
say "night8 pilot done"
