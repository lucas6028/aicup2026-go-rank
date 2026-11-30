#!/usr/bin/env bash
# rank-031: direction A of one config with the fitted setup <tag> (label-free: enc ex ens idc evid of idpipe).
#   apply.sh <cfg: xdev|all|xho> <tag> <runs of the config, comma separated; first = primary>
# -> data/oppid/<cfg>/LL_<set>_<tag>.npz. No label of the left-out part is read. Scoring is a separate, logged step.
set -u
CFG=$1; TAG=$2; RUNS=$3
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
T24=logs/trials/rank-024-loo-gallery-fpp
if [ $CFG = xho ]; then export HOLDOUT_FINAL=1; fi          # the draws' game lists only; no holdout label is read here
export CUDA_VISIBLE_DEVICES="" IDPIPE_TAG=_$TAG IDPIPE_FIT=$TAG IDPIPE_RUNS="$CFG:$RUNS"
EXS=$($PY -c "import json; print('ex' if json.load(open('$T24/fit_$TAG.json')).get('ex') else '')")
for st in enc $EXS ens idc evid; do
  $PY src/idpipe.py $CFG $st > $T/${TAG}_${CFG}_$st.txt 2>&1 || { echo "FAIL $CFG $st"; tail -5 $T/${TAG}_${CFG}_$st.txt; exit 1; }
  if grep -qi "GUARD fail" $T/${TAG}_${CFG}_$st.txt; then echo "GUARD FAILED in $CFG $st"; exit 1; fi
  echo "$(date '+%m-%d %T') $CFG $st: $(grep -c '^GUARD ok' $T/${TAG}_${CFG}_$st.txt) GUARD ok lines"
done
grep -h "label-free" $T/${TAG}_${CFG}_idc.txt $T/${TAG}_${CFG}_evid.txt | tail -3
echo "$(date '+%m-%d %T') apply $CFG $TAG done"
