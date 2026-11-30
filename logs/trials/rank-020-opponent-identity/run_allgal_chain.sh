#!/usr/bin/env bash
# rank-020, TEST SUBMISSION ONLY: NB scores for the all-players gallery, then (once the encoder data/sid/final1
# has finished) the candidates. One Python process at a time; finished steps are skipped, so it can be rerun.
# Run from Task2_Project/:  bash logs/trials/rank-020-opponent-identity/run_allgal_chain.sh
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe"
T=logs/trials/rank-020-opponent-identity
L=$T/final_gallery_nb.txt
step() { echo "=== $(date '+%m-%d %H:%M:%S') $*" >> "$L"; }
[ -f data/oppid/nbF_test.npz ] || { step "s9 FINAL"; "$PY" -X utf8 $T/s9_nb_for_A.py data/sid/final1 test FINAL >> "$L" 2>&1 || exit 1; }
[ -f data/oppid/nbq_final_q_test.npz ] || { step "s11 FINAL"; "$PY" -X utf8 $T/s11_nb_for_B.py FINAL >> "$L" 2>&1 || exit 1; }
[ -f data/oppid/nbF_poolB_top.npz ] || { step "s13 FINAL"; "$PY" -X utf8 $T/s13_nb_poolB.py data/sid/final1 FINAL >> "$L" 2>&1 || exit 1; }
step "NB files ready; waiting for the encoder"
until grep -q "DONE:" data/sid/final1/train.log 2>/dev/null; do sleep 60; done
step "run_final_gallery.sh"
bash $T/run_final_gallery.sh >> $T/final_gallery_stdout.txt 2>&1 || { step "run_final_gallery.sh FAILED"; exit 1; }
step "all done"
