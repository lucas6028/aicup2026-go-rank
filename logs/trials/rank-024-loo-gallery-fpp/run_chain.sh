#!/usr/bin/env bash
# rank-024: apply a fitted direction-A setup (fit file from config val) to the leave-dev-out gallery and to the
# all-players gallery, score dev (stack x A, NO direction B) and write the test candidate.
#
#   run_chain.sh <tag> <xdev runs, comma separated> <all runs> <dev read number> [candidate name]
#
# The fit logs/trials/rank-024-loo-gallery-fpp/fit_<tag>.json must exist (config val). Reads DEV LABELS once (s1_score).
# Run from Task2_Project. CPU only.
set -u
TAG=$1; XDEV=$2; ALL=$3; READ=$4; NAME=${5:-}
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-024-loo-gallery-fpp
export CUDA_VISIBLE_DEVICES="" IDPIPE_TAG=_$TAG IDPIPE_FIT=$TAG IDPIPE_RUNS="xdev:$XDEV;all:$ALL"
EXS=$($PY -c "import json; print('ex' if json.load(open('$T/fit_$TAG.json')).get('ex') else '')")
for cfg in xdev all; do
  for st in enc $EXS ens idc evid; do
    $PY src/idpipe.py $cfg $st > $T/${TAG}_${cfg}_$st.txt 2>&1 || { echo "FAIL $cfg $st"; tail -5 $T/${TAG}_${cfg}_$st.txt; exit 1; }
    grep -c "^GUARD ok" $T/${TAG}_${cfg}_$st.txt | sed "s/^/$cfg $st: GUARD ok lines /"
    if grep -q "GUARD FAIL\|GUARD fail" $T/${TAG}_${cfg}_$st.txt; then echo "GUARD FAILED in $cfg $st"; exit 1; fi
  done
done
# direction A only: the same files with the B term set to zero
$PY - <<EOF
import numpy as np
for f in ('data/oppid/xdev/LL_dev_e2.npz', 'data/oppid/xdev/LL_dev_$TAG.npz'):
    z = np.load(f)
    np.savez(f[:-4] + '_A.npz', LLa=z['LLa'], LLb=np.zeros_like(z['LLb']))
EOF
OUTF=$T/dev_read_${READ}_xdev_${TAG}_A.txt
$PY $T/s1_score.py ref=data/oppid/xdev/LL_dev_e2_A.npz data/oppid/xdev/LL_dev_${TAG}_A.npz 2>&1 | grep -v "A alone\|B alone" | tee $OUTF
if [ -n "$NAME" ]; then
  $PY $T/c1_candidate.py $NAME A=data/oppid/all/LL_test_$TAG.npz cmp=$T/candidates/candidate_20261114_e2_legacyB.csv cmp=$T/candidates/candidate_20261114_allgal_legacy_check.csv 2>&1 | tee $T/${TAG}_candidate.txt
fi
