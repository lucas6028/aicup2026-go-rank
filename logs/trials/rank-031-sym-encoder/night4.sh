#!/usr/bin/env bash
# rank-031, from 2026-11-19 20:00 (notes.md section 7): leave-out members of S2, direction A with fit r31s2, and the
# ONE pre-registered form "C6 with A = mean(e2dp, r31s2)": dev read 9, candidate, label-free holdout products.
# Sequential on the PC. Run from Task2_Project, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
TAG=r31s2
FORM=e2dp+r31s2
say() { echo "$(date '+%m-%d %T') $*"; }

bash $T/member.sh xdev sid_xdev_w192_sym sid_xdev_w192 || { say "xdev w192 failed"; exit 1; }
bash $T/member.sh xdev sid_xdev_d20_sym sid_xdev_d20 || { say "xdev d20 failed"; exit 1; }
bash $T/apply.sh xdev $TAG sid_xdev_d20_sym,sid_xdev_w192_sym || { say "xdev apply failed"; exit 1; }
say "DEV READ 9 (pre-registered, notes.md section 7): C6 with direction A = $FORM"
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $FORM dev 2>&1 | grep -v -i warn | tee $T/dev_read_9_${FORM}.txt

bash $T/member.sh all sid_all_w192_sym sid_all_w192 || { say "all w192 failed"; exit 1; }
bash $T/member.sh all sid_all_d20_sym sid_all_d20 || { say "all d20 failed"; exit 1; }
bash $T/apply.sh all $TAG sid_all_d20_sym,sid_all_w192_sym || { say "all apply failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $FORM test 20261120_c7_ens_e2dp_r31s2 2>&1 | grep -v -i warn | tee $T/c7_candidate.txt

bash $T/member.sh xho sid_xho_w192_sym sid_xho_w192 || { say "xho w192 failed"; exit 1; }
bash $T/member.sh xho sid_xho_d20_sym sid_xho_d20 || { say "xho d20 failed"; exit 1; }
bash $T/apply.sh xho $TAG sid_xho_d20_sym,sid_xho_w192_sym || { say "xho apply failed"; exit 1; }
say "night4 chain done (holdout NOT read)"
