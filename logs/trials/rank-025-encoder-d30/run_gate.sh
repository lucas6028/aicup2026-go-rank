#!/usr/bin/env bash
# rank-025 gate (section 4a of notes.md): fit G1 = d30 + w192 and G2 = d20 + w192 + d30 in config val exactly like
# e2dp (enc, exemplars, beta, identity model with exemplars, a/c0, personal profiles), then score CALIB only.
# Reads calib labels (fit_a, fit_pp, the score); never dev or holdout labels. Run from Task2_Project. CPU only.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-025-encoder-d30
T24=logs/trials/rank-024-loo-gallery-fpp
export CUDA_VISIBLE_DEVICES=""
fit() {
  local tag=$1 runs=$2
  export IDPIPE_TAG=_$tag IDPIPE_FIT=$tag IDPIPE_RUNS="val:$runs"
  if [ -e $T24/fit_$tag.json ]; then echo "fit_$tag.json exists already; refusing to overwrite"; exit 1; fi
  for st in enc ex fit_beta fit_idc ens idc fit_a fit_pp evid; do
    if [ $st = fit_idc ]; then export IDPIPE_EX=1; else unset IDPIPE_EX; fi
    $PY src/idpipe.py val $st > $T/${tag}_val_$st.txt 2>&1 || { echo "FAIL $tag $st"; tail -5 $T/${tag}_val_$st.txt; exit 1; }
    if grep -qi "GUARD fail" $T/${tag}_val_$st.txt; then echo "GUARD FAILED in $tag $st"; exit 1; fi
    echo "$(date +%T) $tag $st: $(grep -c '^GUARD ok' $T/${tag}_val_$st.txt) GUARD ok lines"
  done
  cp $T24/fit_$tag.json $T/
}
fit r25g1 sid_val_d30,sid_val_w192
fit r25g2 sid_val_d20,sid_val_w192,sid_val_d30
$PY $T24/s1_score.py set=calib ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_r25g1.npz data/oppid/val/LL_calib_r25g2.npz > $T/gate_calib_compare.txt 2>&1
cat $T/gate_calib_compare.txt
echo "$(date +%T) gate done"
