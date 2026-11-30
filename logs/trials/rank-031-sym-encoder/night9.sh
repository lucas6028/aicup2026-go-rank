#!/usr/bin/env bash
# rank-031 section 14: a third evidence set S3 from the two 10 x 128 encoder families, fine-tuned like S2.
# (night7.sh without the wait and without the leave-holdout-out members; notes.md section 20.) Calib gate first (score_add.py); only if it passes: leave-dev-out members, dev read 10,
# all-players members and the candidate, leave-holdout-out members (label-free). Sequential on the PC, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
V=data/oppid/val
TAG=r31s3
FORM=e2dp+r31s2+r31s3
say() { echo "$(date '+%m-%d %T') $*"; }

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

say "night9 done after the dev read; the all-players members are night9b.sh, by hand, only if C8 - C7 >= 1 paired SE"
