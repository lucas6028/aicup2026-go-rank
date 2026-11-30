#!/usr/bin/env bash
# rank-020: THE single holdout run (protocol rank-011 section 3). NOT to be run without the user's word.
# Scores, once: the frozen stack (final_l1) on all 200 holdout draws, and stack vs stack x identity (the pipeline
# of S013: calibrated identity model, validation gallery) on draws 0-7, with every decoder.
# Nothing is fitted here. Run from Task2_Project/:  bash logs/trials/rank-020-opponent-identity/run_holdout.sh
set -u
export HOLDOUT_FINAL=1
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe"
T=logs/trials/rank-020-opponent-identity
RUN=data/sid/run1
L=$T/holdout_run.txt
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*" | tee -a "$L"; }
[ -f data/oppid/idc_sim_LL_holdout.npz ] && { echo "holdout has already been scored (data/oppid/idc_sim_LL_holdout.npz exists)"; exit 1; }
step "holdout pool gids"
"$PY" -X utf8 -c "import sys; sys.path.insert(0, 'src'); import numpy as np, evalkit as ek; g = np.unique(ek.make_draws('holdout', R=200)['gids']); np.save('data/oppid/rows_holdout.npy', g); print(len(g), 'holdout pool games')" >> "$L" 2>&1 || exit 1
step "guard: hash of all other embedding rows, before"
"$PY" -X utf8 $T/s25_emb_guard.py $RUN data/oppid/rows_holdout.npy >> "$L" 2>&1 || exit 1
step "embeddings of the holdout games (both sides) written into the run1 files"
"$PY" -X utf8 src/sid/infer.py --run $RUN --ckpt best.pth --sets train_own,train_opp --own-rows data/oppid/rows_holdout.npy --opp-rows data/oppid/rows_holdout.npy --update >> "$L" 2>&1 || exit 1
step "guard: hash of all other embedding rows, after (must equal the hash before)"
"$PY" -X utf8 $T/s25_emb_guard.py $RUN data/oppid/rows_holdout.npy >> "$L" 2>&1 || exit 1
step "encoder scores (simho)"
"$PY" -X utf8 $T/s6_nn_scores.py $RUN simho w >> "$L" 2>&1 || exit 1
step "NB scores of the holdout opponent sides"
"$PY" -X utf8 $T/s9_nb_for_A.py $RUN holdout >> "$L" 2>&1 || exit 1
step "NB question profiles of the holdout questions against pool B"
"$PY" -X utf8 $T/s11_nb_for_B.py HOLDOUT >> "$L" 2>&1 || exit 1
step "calibrated identity model applied (no fitting)"
"$PY" -X utf8 $T/s15_idcal.py $RUN nnwc_sim model=s15_model_idc_sim.json only=holdout >> "$L" 2>&1 || exit 1
step "THE holdout scoring"
"$PY" -X utf8 $T/s5_evidence.py holdout idc_sim name=idc_sim final=1 rmax=8 > $T/holdout_result.txt 2>&1 || exit 1
step "done"
