#!/usr/bin/env bash
# rank-032: the two Kaggle runs the user approved on 2026-11-19 (quota reset 2026-11-21 08:00 local):
#   kaggle_1121.sh chain      rank-028's per-move chain (kaggle/permove/chain_d20.sh start; about 22 h; own log)
#   kaggle_1121.sh hsl        push the opponent-side humanSL kernel (kaggle/humansl_opp, prepared in rank-014; ~1.6 h),
#                             wait for it, download, merge the shards -> data/humansl/humansl_opp_{dev,holdout,calib,test}.npz
# Run from Task2_Project, detached, each mode in its own process. Nothing here reads a label.
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=$P/logs/trials/rank-032-stack-v2
K="uvx --with six kaggle"
SLUG=aicup2026-go-humansl-opp
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }
cd $P || exit 1
case ${1:-} in
chain)
    bash kaggle/permove/chain_d20.sh start
    ;;
hsl)
    while true; do
        o=$(cd $P/kaggle && $K kernels push -p humansl_opp 2>&1)
        say "push humansl_opp: $(echo "$o" | tail -1)"
        case "$o" in
            *"successfully pushed"*) break;;
            *"Maximum batch GPU session"*) sleep 300;;
            *) say "push failed"; exit 1;;
        esac
    done
    sleep 120
    last=""
    end=$(( $(date +%s) + 6 * 3600 ))
    while [ $(date +%s) -lt $end ]; do
        st=$(cd "$(cygpath -u "$TEMP")" && timeout 120 $K kernels status haoping6028/$SLUG 2>&1 | grep 'has status' | tail -1)
        [ -n "$st" ] || st="(no status)"
        [ "$st" != "$last" ] && { say "$st"; last="$st"; }
        case "$st" in *COMPLETE*) break;; *ERROR*|*CANCEL*|*FAIL*) say "kernel did not complete"; exit 1;; esac
        sleep 180
    done
    D=$P/data/humansl/_opp_k
    mkdir -p $D
    (cd $D && timeout 3600 $K kernels output haoping6028/$SLUG -p .) || { say "download failed"; exit 1; }
    ls -la $D $D/out 2>/dev/null | head -30
    SRC=$D; [ -d $D/out ] && SRC=$D/out
    $PY kaggle/humansl/merge_shards.py $SRC dev_opp holdout_opp calib_opp test_opp || { say "merge failed"; exit 1; }
    for s in dev holdout calib test; do
        [ -e data/humansl/humansl_opp_$s.npz ] && { say "humansl_opp_$s.npz exists: not overwritten"; continue; }
        mv data/humansl/humansl_${s}_opp.npz data/humansl/humansl_opp_$s.npz
    done
    ls -la data/humansl/humansl_opp_*.npz
    say "humansl_opp ready"
    ;;
*) echo "usage: $0 chain|hsl"; exit 2;;
esac
