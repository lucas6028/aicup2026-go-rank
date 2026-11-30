#!/usr/bin/env bash
# rank-031 calib gate (section 3 of notes.md): fit a composition in config val exactly like e2dp (enc, exemplars, beta,
# identity model with exemplars, a/c0, personal profiles), then score CALIB only against e2dp.
#   run_gate.sh <tag> <val runs, comma separated>        e.g.  run_gate.sh r31s1 sid_val_d20_sym,sid_val_w192
# Reads calib labels (fit_a, fit_pp, the score); never dev or holdout labels. Run from Task2_Project.
set -u
TAG=$1; RUNS=$2
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
T24=logs/trials/rank-024-loo-gallery-fpp
export CUDA_VISIBLE_DEVICES=""
export IDPIPE_TAG=_$TAG IDPIPE_FIT=$TAG IDPIPE_RUNS="val:$RUNS"
if [ -e $T24/fit_$TAG.json ]; then echo "fit_$TAG.json exists already; refusing to overwrite"; exit 1; fi
for st in enc ex fit_beta fit_idc ens idc fit_a fit_pp evid; do
  if [ $st = fit_idc ]; then export IDPIPE_EX=1; else unset IDPIPE_EX; fi
  $PY src/idpipe.py val $st > $T/${TAG}_val_$st.txt 2>&1 || { echo "FAIL $TAG $st"; tail -5 $T/${TAG}_val_$st.txt; exit 1; }
  if grep -qi "GUARD fail" $T/${TAG}_val_$st.txt; then echo "GUARD FAILED in $TAG $st"; exit 1; fi
  echo "$(date +%T) $TAG $st: $(grep -c '^GUARD ok' $T/${TAG}_val_$st.txt) GUARD ok lines"
done
cp $T24/fit_$TAG.json $T/
$PY $T24/s1_score.py set=calib ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_$TAG.npz > $T/${TAG}_gate_calib_compare.txt 2>&1
cat $T/${TAG}_gate_calib_compare.txt
echo "$(date +%T) gate $TAG done"
