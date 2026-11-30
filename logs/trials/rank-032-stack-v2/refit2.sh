#!/usr/bin/env bash
# rank-032: refit the L1 stack for a variant of spec.py; every product under the variant name as tag.
#   bash logs/trials/rank-032-stack-v2/refit2.sh VARIANT STEP
# STEP (in this order; "all" runs them in a row): feat_a feat_b feat_c cv_a cv_b combine final dev2calib holdout
#   combine    THE out-of-fold dev score of the stack alone is printed and one dev_evals.tsv row is written
#   final      build_final2.py -> data/stack/final_l1_ord_tau_full_<V>.npz, test_qlogp_<V>.npz
#   dev2calib  rank-028 post/dev2calib.py <V> -> data/oppid/stack_dev2calib_<V>.npz
#   holdout    stack_holdout.py <V> -> data/oppid/stack_holdout_<V>.npz (label-free; nothing is scored)
# A copy of rank-028 post/refit.sh with the source list taken from spec.py. Never overwrites; frozen products untouched.
set -euo pipefail
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-032-stack-v2
T28=$P/logs/trials/rank-028-permove-d20/post
V=${1:?usage: refit2.sh VARIANT STEP}
STEP=${2:?usage: refit2.sh VARIANT STEP}
export CUDA_VISIBLE_DEVICES=""
cd $P
refuse() { echo "REFUSED: $*" >&2; exit 2; }
OUT=$($PY -X utf8 $T/spec.py "$V" | tr -d "\r") || refuse "spec.py refused variant $V"
mapfile -t LINES <<< "$OUT"
SRC=${LINES[0]}; CFG=${LINES[1]}; MFLAGS=("${LINES[@]:2}")
TAG=$V
PART=data/stack/partial_${CFG}__$TAG.npz
OOF=data/stack/oof_${CFG}__$TAG.npz
FINAL=data/stack/final_l1_ord_tau_full_$TAG.npz
QL=data/stack/test_qlogp_$TAG.npz
D2C=data/oppid/stack_dev2calib_$TAG.npz
HO=data/oppid/stack_holdout_$TAG.npz
absent() { for f in "$@"; do [ ! -e "$f" ] || refuse "$f exists (step $STEP never overwrites)"; done; }
present() { for f in "$@"; do [ -e "$f" ] || refuse "$f missing (run the earlier step first)"; done; }
case "$STEP" in
    feat_a|feat_b|feat_c) ;;
    cv_a|all)  absent $PART $OOF $FINAL $QL $D2C $HO;;
    cv_b)      present $PART; absent $OOF;;
    combine)   present $PART; absent $OOF;;
    final)     present $OOF; absent $FINAL $QL;;
    dev2calib) present $FINAL; absent $D2C;;
    holdout)   present $FINAL; absent $HO;;
    *) refuse "unknown STEP $STEP";;
esac
run() {
    local name=$1 t0 rc=0 log=$T/${TAG}_$1.log
    shift
    t0=$(date +%s)
    { echo "=== refit2.sh $name VARIANT=$V [$(date "+%F %T")]"; echo "+ $*"; } | tee -a "$log"
    "$@" 2>&1 | tee -a "$log" || rc=${PIPESTATUS[0]}
    echo "--- $name: exit $rc, $(( $(date +%s) - t0 )) s [$(date "+%F %T")]" | tee -a "$log"
    [ $rc = 0 ] || { echo "FAILED: $name (log $log)"; exit $rc; }
}
ST="$PY -X utf8 src/stacker.py"
CV=(devcv --sources $SRC --variant ord_tau "${MFLAGS[@]}" --curve --out-tag "$TAG" --stage R32 --note "rank-032 stack $V: $SRC")
do_step() {
    case "$1" in
        feat_a)    run feat_a $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets dev,n5,n10;;
        feat_b)    run feat_b $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets n15,n20;;
        feat_c)    run feat_c $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets calib,test;;
        cv_a)      run cv_a $ST "${CV[@]}" --folds 0,1,2;;
        cv_b)      run cv_b $ST "${CV[@]}" --folds 3,4;;
        combine)   run combine $ST "${CV[@]}" --combine;;
        final)     run final $PY -X utf8 $T/build_final2.py "$V";;
        dev2calib) run dev2calib $PY -X utf8 $T28/dev2calib.py "$TAG";;
        holdout)   run holdout $PY -X utf8 $T/stack_holdout.py "$TAG";;
    esac
}
if [ "$STEP" = all ]; then
    for s in feat_a feat_b feat_c cv_a cv_b combine final dev2calib holdout; do do_step $s; done
else
    do_step "$STEP"
fi
