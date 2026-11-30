#!/usr/bin/env bash
# rank-028 post step 1: the per-move contract files of a NEW stack member, from its Kaggle feature files.
#   bash logs/trials/rank-028-permove-d20/post/post_calib.sh TAG FEATDIR        e.g.  permove_d20 data/preds/permove/d20
# own moves      : rank-015 calib.py fits the calibrator on the calibration players (train_v2 only) from FEATDIR/feats
#                  -> data/preds/permove/TAG_{dev,holdout,test,calib}.npz + TAG_calibration.json
# opponent moves : TAG's own calibrator applied unchanged (no refit, as rank-015 opp_run.sh) from FEATDIR/feats_opp
#                  -> data/preds/permove/TAG_opp_{dev,holdout,test,calib}.npz
# then check_outputs.py on both (coverage, unique gids, finite logp, n_moves). --score-dev 0: no dev labels are read
# here (rank-028 notes section 3: the stack refit is the one dev read). Refuses the frozen tags and existing outputs.
# Log: post/${LOGPREFIX:-TAG}_post_calib.log. CPU only, one Python process at a time.
set -euo pipefail
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-028-permove-d20/post
TAG=${1:?usage: post_calib.sh TAG FEATDIR}
FEATDIR=${2:?usage: post_calib.sh TAG FEATDIR}
export CUDA_VISIBLE_DEVICES=""
cd $P
refuse() { echo "REFUSED: $*" >&2; exit 2; }

case "$TAG" in
    permove|permove_opp|permove_pc|permove_pc_opp) refuse "TAG '$TAG' is a frozen member";;
esac
[[ "$TAG" =~ ^[a-z0-9_]+$ ]] || refuse "TAG '$TAG': lower-case letters, digits and _ only"
[[ "$TAG" != *_opp ]] || refuse "TAG '$TAG' ends in _opp (the opponent files get TAG_opp)"
D=data/preds/permove
OUTS="$D/${TAG}_calibration.json"
for s in dev holdout test calib; do OUTS="$OUTS $D/${TAG}_$s.npz $D/${TAG}_opp_$s.npz"; done
for f in $OUTS; do [ ! -e "$f" ] || refuse "$f exists; this script never overwrites"; done
for s in dev holdout test calib; do
    for sub in feats feats_opp; do
        [ -s "$FEATDIR/$sub/feat_$s.npz" ] || refuse "$FEATDIR/$sub/feat_$s.npz missing"
    done
done

LOG=$T/${LOGPREFIX:-$TAG}_post_calib.log
exec > >(tee -a "$LOG") 2>&1
run() {   # name cmd...: time it, stop the script on a non-zero exit
    local name=$1 t0 rc=0
    shift
    t0=$(date +%s)
    echo "=== $name [$(date '+%F %T')]"
    echo "+ $*"
    "$@" || rc=$?
    echo "--- $name: exit $rc, $(( $(date +%s) - t0 )) s"
    [ $rc = 0 ] || { echo "FAILED: $name"; exit $rc; }
}
echo "##### post_calib.sh TAG=$TAG FEATDIR=$FEATDIR [$(date '+%F %T')]"
ls -la "$FEATDIR/feats" "$FEATDIR/feats_opp"
run own_calib $PY -X utf8 src/permove/calib.py --feat-dir "$FEATDIR/feats" --out-dir $D --sets dev,holdout,test,calib \
    --R 100 --tag "$TAG" --score-dev 0
run opp_apply $PY -X utf8 src/permove/calib.py --feat-dir "$FEATDIR/feats_opp" --out-dir $D --sets dev,holdout,test,calib \
    --tag "${TAG}_opp" --apply-json "$D/${TAG}_calibration.json" --score-dev 0
run own_check $PY -X utf8 src/permove/check_outputs.py --tag "$TAG"
run opp_check $PY -X utf8 src/permove/check_outputs.py --tag "${TAG}_opp" --opp 1
sha256sum $OUTS
echo "##### post_calib.sh done [$(date '+%F %T')]"
