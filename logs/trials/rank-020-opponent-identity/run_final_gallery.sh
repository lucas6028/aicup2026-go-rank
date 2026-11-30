#!/usr/bin/env bash
# rank-020, TEST SUBMISSION ONLY: gallery = every labelled player (encoder data/sid/final1, all-players mode).
# Nothing here may be used to score calib, dev or holdout: those players are classes of this encoder.
# The match parameters, beta and rho are the ones fitted with the validation gallery (s5_params_ens_sim_nbq.json).
# Needs: data/sid/final1/best.pth (training finished) and the NB files nbF_test, nbF_poolB_top, nbq_final_q_test
# (s9 / s13 / s11 FINAL). Run from Task2_Project/:  bash logs/trials/rank-020-opponent-identity/run_final_gallery.sh
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe"
T=logs/trials/rank-020-opponent-identity
RUN=data/sid/final1
L=$T/final_gallery.txt
step() { echo "=== $(date +%H:%M:%S) $*" | tee -a "$L"; }
grep -q "DONE:" $RUN/train.log || { echo "encoder final1 has not finished"; exit 1; }
for f in nbF_test.npz nbF_poolB_top.npz nbq_final_q_test.npz; do [ -f data/oppid/$f ] || { echo "missing data/oppid/$f"; exit 1; }; done
step "embeddings: opponent side of every training game, both sides of the test games"
"$PY" -X utf8 src/sid/infer.py --run $RUN --ckpt best.pth --sets train_opp,test_own,test_opp >> "$L" 2>&1 || exit 1
step "encoder scores, all-players gallery"
"$PY" -X utf8 $T/s6_nn_scores.py $RUN final w >> "$L" 2>&1 || exit 1
step "encoder + NB re-ranking (beta fixed at the validated value)"
"$PY" -X utf8 $T/s10_ensemble.py $RUN nnwc_final beta=0.04320382969730307 poolb=1 >> "$L" 2>&1 || exit 1
step "test evidence and candidates"
"$PY" -X utf8 $T/s5_evidence.py test ens_sim name=ens_sim_nbq gal=final tag=20261111_ens_nbq_allgal > $T/final_gallery_test.txt 2>&1 || exit 1
"$PY" -X utf8 $T/s5_evidence.py test ens_sim name=ens_sim_nbq gal=final tag=20261111_ens_nbq_allgal_a10 stack=test_qlogp_a10_v3_full_20261110.npz > $T/final_gallery_test_a10.txt 2>&1 || exit 1
step "calibrated identity model (s15, fitted with the validation gallery) applied to the all-players candidates"
"$PY" -X utf8 $T/s15_idcal.py $RUN nnwc_final model=s15_model_idc_sim.json >> "$L" 2>&1 || exit 1
"$PY" -X utf8 $T/s5_evidence.py test idc_sim name=idc_sim gal=final tag=20261111_idc_allgal > $T/final_gallery_test_idc.txt 2>&1 || exit 1
"$PY" -X utf8 $T/s5_evidence.py test idc_sim name=idc_sim gal=final tag=20261111_idc_allgal_a10 stack=test_qlogp_a10_v3_full_20261110.npz > $T/final_gallery_test_idc_a10.txt 2>&1 || exit 1
step "joint-balance decoding of the all-players candidates (s22)"
"$PY" -X utf8 $T/s22_joint_balance.py idc_sim 20261111_idc_allgal idc_final > $T/final_gallery_s22.txt 2>&1 || exit 1
step "the same with the averaged stack as base (s23)"
"$PY" -X utf8 $T/s23_stack_average.py idc_sim 20261111_idc > $T/final_gallery_s23.txt 2>&1 || exit 1
step "unconstrained decoding of the all-players candidate (s24)"
"$PY" -X utf8 $T/s24_free_vs_balanced.py idc_sim 20261111_idc_allgal idc_final > $T/final_gallery_s24.txt 2>&1 || exit 1
step "done"
