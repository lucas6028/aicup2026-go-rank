#!/usr/bin/env bash
# rank-031 section 14: a third evidence set S3 from the two 10 x 128 encoder families, fine-tuned like S2.
# Starts when night6.sh is done. Calib gate first (score_add.py); only if it passes: leave-dev-out members, dev read 10,
# all-players members and the candidate, leave-holdout-out members (label-free). Sequential on the PC, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
V=data/oppid/val
TAG=r31s3
FORM=e2dp+r31s2+r31s3
say() { echo "$(date '+%m-%d %T') $*"; }
until grep -qE "night6 chain done|failed|FAILED" $T/night6.log 2>/dev/null; do sleep 60; done
grep -q "night6 chain done" $T/night6.log || { say "night6 did not finish cleanly: not starting"; exit 1; }

bash $T/member3.sh val sid_val_s7c_sym sid_val_s7_crop 7 || { say "val s7c failed"; exit 1; }
bash $T/member3.sh val sid_val_s2026_sym run1 2026 || { say "val s2026 failed"; exit 1; }
bash $T/run_gate.sh $TAG sid_val_s7c_sym,sid_val_s2026_sym 2>&1 | tee $T/${TAG}_gate_run.txt
CUDA_VISIBLE_DEVICES="" $PY $T/score_add.py $V/LL_calib_$TAG.npz $V/LL_calib_e2dp.npz $V/LL_calib_r31s2.npz 2>&1 | grep -v -i warn | tee $T/${TAG}_calib_add.txt
grep -q "GATE.*PASS" $T/${TAG}_calib_add.txt || { say "calib gate of the third set: FAIL or missing. Stopping (C7 stays)."; exit 3; }

bash $T/member3.sh xdev sid_xdev_s7c_sym sid_xdev_s7crop 7 || { say "xdev s7c failed"; exit 1; }
bash $T/member3.sh xdev sid_xdev_s2026_sym xdev_s2026 2026 || { say "xdev s2026 failed"; exit 1; }
bash $T/apply.sh xdev $TAG sid_xdev_s7c_sym,sid_xdev_s2026_sym || { say "xdev apply failed"; exit 1; }
say "DEV READ 10 (pre-registered, notes.md section 14): C6 rules with direction A = $FORM, paired to C7"
CUDA_VISIBLE_DEVICES="" R31_REF=e2dp+r31s2 $PY $T/r31.py $FORM dev 2>&1 | grep -v -i warn | tee $T/dev_read_10_${FORM}.txt

bash $T/member3.sh all sid_all_s7c_sym sid_all_s7crop 7 || { say "all s7c failed"; exit 1; }
bash $T/member3.sh all sid_all_s2026_sym final1 2026 || { say "all s2026 failed"; exit 1; }
bash $T/apply.sh all $TAG sid_all_s7c_sym,sid_all_s2026_sym || { say "all apply failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $FORM test 20261122_c8_ens3 2>&1 | grep -v -i warn | tee $T/c8_candidate.txt

bash $T/member3.sh xho sid_xho_s7c_sym sid_xho_s7crop 7 || { say "xho s7c failed"; exit 1; }
bash $T/member3.sh xho sid_xho_s2026_sym xho_s2026 2026 || { say "xho s2026 failed"; exit 1; }
bash $T/apply.sh xho $TAG sid_xho_s7c_sym,sid_xho_s2026_sym || { say "xho apply failed"; exit 1; }
say "night7 chain done (holdout NOT read)"
