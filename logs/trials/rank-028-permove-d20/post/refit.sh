#!/usr/bin/env bash
# rank-028 post step 2: refit the L1 stack with MEMBER as a third per-move member, every product under a NEW tag.
#   bash logs/trials/rank-028-permove-d20/post/refit.sh TAG MEMBER STEP      e.g.  d20 permove_d20 feat_a
# STEP (run them in this order, one command each, every one under ~9 min on the PC; 'all' runs the eight in a row):
#   feat_a     stacker cachefeat dev, n5, n10           (question features of the new member set; nothing scored)
#   feat_b     stacker cachefeat n15, n20
#   feat_c     stacker cachefeat calib, test
#   cv_a       devcv --folds 0,1,2 --curve --out-tag TAG  -> data/stack/partial_ord_tau__<sources>__TAG.npz
#   cv_b       devcv --folds 3,4   --curve --out-tag TAG  (appends to the same partial file)
#   combine    devcv --combine --curve --out-tag TAG      -> data/stack/oof_ord_tau__<sources>__TAG.npz, one dev_evals row
#              (THE dev read of rank-028: the stack's out-of-fold dev score is printed and logged)
#   final      post/build_final.py TAG MEMBER   -> data/stack/final_l1_ord_tau_full_TAG.npz, test_qlogp_TAG.npz
#   dev2calib  post/dev2calib.py TAG            -> data/oppid/stack_dev2calib_TAG.npz
# Members = the frozen model's lists + MEMBER / MEMBER_opp (post/members.py reads them from the frozen model).
# Same sources, variant ord_tau, 5 outer player folds, inner lambda CV as the frozen stack (rank-017 stage F step 1).
# Every step refuses to overwrite its outputs; the frozen products are never written. Log: post/${LOGPREFIX:-TAG}_STEP.log
# Optional env: STAGE (dev_evals stage, default R28), NOTE (dev_evals note).
set -euo pipefail
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-028-permove-d20/post
TAG=${1:?usage: refit.sh TAG MEMBER STEP}
MEMBER=${2:?usage: refit.sh TAG MEMBER STEP}
STEP=${3:?usage: refit.sh TAG MEMBER STEP (feat_a feat_b feat_c cv_a cv_b combine final dev2calib all)}
STAGE=${STAGE:-R28}
NOTE=${NOTE:-rank-028 refit: permove + $MEMBER, permove_opp + ${MEMBER}_opp (3-member averages)}
export CUDA_VISIBLE_DEVICES=""
cd $P
refuse() { echo "REFUSED: $*" >&2; exit 2; }

[[ "$TAG" =~ ^[a-z0-9_]+$ ]] || refuse "TAG '$TAG': lower-case letters, digits and _ only"
case "$TAG" in 20261110|l1_ord_tau_full_20261110) refuse "TAG '$TAG' is the frozen stack";; esac
SRC=cnn,humansl,engine8,permove,permove_opp,hand,spread8
CFG=ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8
PART=data/stack/partial_${CFG}__$TAG.npz
OOF=data/stack/oof_${CFG}__$TAG.npz
FINAL=data/stack/final_l1_ord_tau_full_$TAG.npz
QL=data/stack/test_qlogp_$TAG.npz
CSV=logs/trials/rank-028-permove-d20/candidates/candidate_l1_ord_tau_full_$TAG.csv
D2C=data/oppid/stack_dev2calib_$TAG.npz
absent() { for f in "$@"; do [ ! -e "$f" ] || refuse "$f exists (step $STEP never overwrites)"; done; }
present() { for f in "$@"; do [ -e "$f" ] || refuse "$f missing (run the earlier step first)"; done; }
case "$STEP" in
    feat_a|feat_b|feat_c) ;;
    cv_a|all)  absent $PART $OOF $FINAL $QL $CSV $D2C;;
    cv_b)      present $PART; absent $OOF;;
    combine)   present $PART; absent $OOF;;
    final)     present $OOF; absent $FINAL $QL $CSV;;
    dev2calib) present $FINAL; absent $D2C;;
    *) refuse "unknown STEP '$STEP' (feat_a feat_b feat_c cv_a cv_b combine final dev2calib all)";;
esac
FLAGS=$($PY -X utf8 $T/members.py "$MEMBER") || refuse "members.py refused MEMBER '$MEMBER'"
mapfile -t MFLAGS <<< "${FLAGS//$'\r'/}"     # Windows python prints \r\n

run() {   # name cmd...: own log, timed, stop on a non-zero exit
    local name=$1 t0 rc=0 log=$T/${LOGPREFIX:-$TAG}_$1.log
    shift
    t0=$(date +%s)
    {
        echo "=== refit.sh $name TAG=$TAG MEMBER=$MEMBER [$(date '+%F %T')]"
        echo "+ $*"
    } | tee -a "$log"
    "$@" 2>&1 | tee -a "$log" || rc=${PIPESTATUS[0]}
    echo "--- $name: exit $rc, $(( $(date +%s) - t0 )) s [$(date '+%F %T')]" | tee -a "$log"
    [ $rc = 0 ] || { echo "FAILED: $name (log $log)"; exit $rc; }
}
ST="$PY -X utf8 src/stacker.py"
CV=(devcv --sources $SRC --variant ord_tau "${MFLAGS[@]}" --curve --out-tag "$TAG" --stage "$STAGE" --note "$NOTE")
do_step() {
    case "$1" in
        feat_a)    run feat_a $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets dev,n5,n10;;
        feat_b)    run feat_b $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets n15,n20;;
        feat_c)    run feat_c $ST cachefeat --sources $SRC "${MFLAGS[@]}" --sets calib,test;;
        cv_a)      run cv_a $ST "${CV[@]}" --folds 0,1,2;;
        cv_b)      run cv_b $ST "${CV[@]}" --folds 3,4;;
        combine)   run combine $ST "${CV[@]}" --combine;;
        final)     run final $PY -X utf8 $T/build_final.py "$TAG" "$MEMBER";;
        dev2calib) run dev2calib $PY -X utf8 $T/dev2calib.py "$TAG";;
    esac
}
if [ "$STEP" = all ]; then
    for s in feat_a feat_b feat_c cv_a cv_b combine final dev2calib; do do_step $s; done
else
    do_step "$STEP"
fi
