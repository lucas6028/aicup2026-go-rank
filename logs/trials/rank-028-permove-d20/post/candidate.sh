#!/usr/bin/env bash
# rank-028 post step 4: the test candidate of the TAG stack x direction A (S018's A: data/oppid/all/LL_test_e2dp.npz,
# no B, expected-score decoding), label-free.
#   bash logs/trials/rank-028-permove-d20/post/candidate.sh TAG
# 1. self-check: the FROZEN stack (test_qlogp_l1_ord_tau_full_20261110.npz) through the same adapter + writer must give
#    S018 (logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv) byte for byte; stops otherwise (temporary files only).
# 2. adapter: data/stack/test_qlogp_TAG.npz -> data/oppid/qlogp_test_TAG.npz (qid + stack, idc question order).
# 3. writer : logs/trials/rank-028-permove-d20/candidates/candidate_<yyyymmdd>_TAG.csv in sample order, answers per
#    level, differences vs S018 (public / private). Nothing is uploaded. Refuses to overwrite.
# Log: post/${LOGPREFIX:-TAG}_candidate.log
set -euo pipefail
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-028-permove-d20/post
TAG=${1:?usage: candidate.sh TAG}
export CUDA_VISIBLE_DEVICES=""
cd $P
refuse() { echo "REFUSED: $*" >&2; exit 2; }
[[ "$TAG" =~ ^[a-z0-9_]+$ ]] || refuse "TAG '$TAG': lower-case letters, digits and _ only"
S018=logs/submissions/2026-11-15_0747_rank_loo-e2dp.csv
A=data/oppid/all/LL_test_e2dp.npz
QL=data/stack/test_qlogp_$TAG.npz
AD=data/oppid/qlogp_test_$TAG.npz
NAME=$(date +%Y%m%d)_$TAG
CSV=logs/trials/rank-028-permove-d20/candidates/candidate_$NAME.csv
[ -e "$QL" ] || refuse "$QL missing (run refit.sh TAG MEMBER final first)"
# the pre-registered rule (notes.md section 3): a candidate only after score.py's PASS TEST passed
SC=$T/${TAG}_score.txt
[ "${FORCE:-0}" = 1 ] || grep -q '^PASS TEST .*-> PASS$' "$SC" 2>/dev/null \
    || refuse "$SC has no passing PASS TEST line (FORCE=1 overrides, only by an explicit decision)"
for f in $AD $CSV; do [ ! -e "$f" ] || refuse "$f exists; candidate.sh never overwrites"; done

LOG=$T/${LOGPREFIX:-$TAG}_candidate.log
exec > >(tee -a "$LOG") 2>&1
run() {
    local name=$1 t0 rc=0
    shift
    t0=$(date +%s)
    echo "=== $name [$(date '+%F %T')]"
    echo "+ $*"
    "$@" || rc=$?
    echo "--- $name: exit $rc, $(( $(date +%s) - t0 )) s"
    [ $rc = 0 ] || { echo "FAILED: $name"; exit $rc; }
}
echo "##### candidate.sh TAG=$TAG [$(date '+%F %T')]"
TMP=$(cygpath -m "$(mktemp -d)")   # Windows form: python gets it as an argument
trap 'rm -rf "$TMP"' EXIT
run selfcheck_adapter $PY -X utf8 $T/adapter.py data/stack/test_qlogp_l1_ord_tau_full_20261110.npz "$TMP/frozen.npz"
run selfcheck_writer $PY -X utf8 $T/candidate.py frozen_selfcheck A=$A stack="$TMP/frozen.npz" out="$TMP" cmp=$S018
sha256sum "$TMP/candidate_frozen_selfcheck.csv" $S018
cmp "$TMP/candidate_frozen_selfcheck.csv" $S018 || { echo "SELF-CHECK FAILED: the frozen stack does not reproduce S018"; exit 1; }
echo "SELF-CHECK PASSED: frozen stack x A through adapter.py + candidate.py == S018 byte for byte"
run adapter $PY -X utf8 $T/adapter.py $QL $AD
run writer $PY -X utf8 $T/candidate.py $NAME A=$A stack=$AD cmp=$S018
sha256sum $AD $CSV
echo "##### candidate.sh done [$(date '+%F %T')]: $CSV (NOT uploaded)"
