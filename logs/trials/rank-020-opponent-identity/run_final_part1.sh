#!/usr/bin/env bash
# rank-020, final encoder (data/sid/run1/best.pth), everything up to the calib fits. Label use: calib only.
# Run from Task2_Project/ in Git Bash:   bash logs/trials/rank-020-opponent-identity/run_final_part1.sh
# The selection between the fitted variants (notes.md 4.2d + amendments) and the single dev read come after.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe"
T=logs/trials/rank-020-opponent-identity
RUN=data/sid/run1
L=$T/final_part1.txt
step() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$L"; }

step "embeddings (best.pth)"
"$PY" -X utf8 src/sid/infer.py --run $RUN --ckpt best.pth --sets train_own,train_opp,test_own,test_opp \
    --own-rows data/oppid/rows_own_sim.npy --opp-rows data/oppid/rows_opp_sim.npy >> "$L" 2>&1 || exit 1
step "encoder scores, sim"
"$PY" -X utf8 $T/s6_nn_scores.py $RUN sim w >> "$L" 2>&1 || exit 1
step "encoder scores, simtest"
"$PY" -X utf8 $T/s6_nn_scores.py $RUN simtest w >> "$L" 2>&1 || exit 1
step "J1: joint fit, B = encoder prototypes"
"$PY" -X utf8 $T/s5_evidence.py joint nnwc_sim rmax=8 > $T/final_J1.txt 2>&1 || exit 1
step "J2: joint fit, B = NB profiles"
"$PY" -X utf8 $T/s5_evidence.py joint nnwc_sim qfiles=nbq_sim name=nnwc_sim_nbq rmax=8 > $T/final_J2.txt 2>&1 || exit 1
step "waiting for the NB pool-B scores (s13) if still running"
until [ -f data/oppid/nb_poolB_top.npz ]; do sleep 20; done
step "ensemble candidates (beta on held-out identity), incl. pool B"
"$PY" -X utf8 $T/s10_ensemble.py $RUN nnwc_sim poolb=1 > $T/final_s10.txt 2>&1 || exit 1
step "J3: joint fit, encoder + NB everywhere, B = NB profiles"
"$PY" -X utf8 $T/s5_evidence.py joint ens_sim qfiles=nbq_sim name=ens_sim_nbq rmax=8 > $T/final_J3.txt 2>&1 || exit 1
step "part 1 done"
