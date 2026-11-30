#!/usr/bin/env bash
# rank-031 section 14: a third evidence set S3 from the two 10 x 128 encoder families, fine-tuned like S2.
# (second half of night9.sh: all-players members and the candidate; night7.sh without the wait and without the leave-holdout-out members; notes.md section 20.) Calib gate first (score_add.py); only if it passes: leave-dev-out members, dev read 10,
# all-players members and the candidate, leave-holdout-out members (label-free). Sequential on the PC, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
V=data/oppid/val
TAG=r31s3
FORM=e2dp+r31s2+r31s3
say() { echo "$(date '+%m-%d %T') $*"; }

bash $T/member3.sh all sid_all_s7c_sym sid_all_s7crop 7 || { say "all s7c failed"; exit 1; }
bash $T/member3.sh all sid_all_s2026_sym final1 2026 || { say "all s2026 failed"; exit 1; }
bash $T/apply.sh all $TAG sid_all_s7c_sym,sid_all_s2026_sym || { say "all apply failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $FORM test 20261122_c8_ens3 2>&1 | grep -v -i warn | tee $T/c8_candidate.txt

say "night9b done"
