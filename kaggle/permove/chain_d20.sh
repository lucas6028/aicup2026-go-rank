#!/usr/bin/env bash
# rank-028: the 20 x 128 per-move model, chained over two Kaggle sessions with ONE LR schedule (1160 train-min).
# For the USER to run from their own Git Bash terminal after the 2026-11-21 08:00 quota reset (~22 h of GPU quota):
#   bash kaggle/permove/chain_d20.sh [start|wait1|s2|wait2]        (output is also appended to the trial's chain_d20.log)
#   start  1. rebuild kernel-d20-s1 / kernel-d20-s2 and stage the code dataset (same commands as the 2026-11-16 prep)
#          2. version the code dataset aicup2026-go-permove-src; wait until Kaggle reports it ready
#          3. push s1 (retried every 5 min while Kaggle's 2-GPU-session cap refuses)
#   wait1  4. poll s1 every 5 min; fetch its logs + jsons (no weights) into the trial's s1/; stop unless COMPLETE with
#             a resumable run/session.json
#   s2     5. push s2 (kernel source = s1's output)
#   wait2  6. poll s2; download its output to data/preds/permove/d20; copy the small logs into the trial's s2/
# Minutes and arithmetic: logs/trials/rank-028-permove-d20/plan_minutes.txt. The Kaggle CLI breaks on -p paths that
# contain a slash, so every push / version / download runs with cwd set and a bare folder name.
set -u
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
T=$P/logs/trials/rank-028-permove-d20
S1=aicup2026-go-permove-d20-s1
S2=aicup2026-go-permove-d20-s2
K="uvx --with six kaggle"
TA='--batch 512 --ch 128 --blocks 20 --lr 1e-3 --eval-every-min 20 --ckpt-every-min 30 --mon-positions 32768'
COMMON=(--schedule-min 1160 --guard-h 11.3 --infer-min-est 90 "--train-args=$TA")
case ${1:-start} in start) n=0;; wait1) n=1;; s2) n=2;; wait2) n=3;; *) echo "usage: $0 [start|wait1|s2|wait2]"; exit 2;; esac
mkdir -p $T
exec > >(tee -a $T/chain_d20.log) 2>&1
cd $P || exit 1
say() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

push() {   # bare kernel folder name under kaggle/permove
    while true; do
        o=$(cd $P/kaggle/permove && $K kernels push -p $1 2>&1)
        say "push $1: $(echo "$o" | tail -1)"
        case "$o" in
            *"successfully pushed"*) return 0;;
            *"Maximum batch GPU session"*) sleep 300;;
            *) return 1;;
        esac
    done
}

wait_kernel() {   # slug -> 0 on COMPLETE, 1 on ERROR / CANCEL, 2 after 13 h without either; failed queries are retried
    local last="" st end=$(( $(date +%s) + 13 * 3600 ))
    while [ $(date +%s) -lt $end ] || { say "no COMPLETE / ERROR after 13 h: giving up on $1"; return 2; }; do
        st=$(cd "$(cygpath -u "$TEMP")" && timeout 120 $K kernels status haoping6028/$1 2>&1 | grep 'has status' | tail -1)
        [ -n "$st" ] || st="(no status: query did not answer)"
        [ "$st" != "$last" ] && { say "$st"; last="$st"; }
        case "$st" in
            *COMPLETE*) return 0;;
            *ERROR*|*CANCEL*|*FAIL*) return 1;;
        esac
        sleep 300
    done
}

if [ $n -le 0 ]; then
    say "1. build"
    $PY -X utf8 kaggle/permove/build.py --mode chain1 --slug $S1 --kernel-dir kaggle/permove/kernel-d20-s1 \
        --train-min 620 "${COMMON[@]}" || exit 1
    out=$($PY -X utf8 kaggle/permove/build.py --mode chain2 --slug $S2 --kernel-dir kaggle/permove/kernel-d20-s2 \
        --ckpt-kernel $S1 "${COMMON[@]}") || exit 1
    echo "$out"
    STAGE=$(cygpath -u "$(echo "$out" | sed -n 's/^staged \([^ ]*\) and .*/\1/p')")
    grep -q -- '--resume' "$STAGE/train.py" && [ -s "$STAGE/calib_pool_gids.txt" ] \
        || { say "stage '$STAGE' lacks the chained train.py or calib_pool_gids.txt"; exit 1; }
    say "2. version the code dataset from $STAGE"
    (cd "$STAGE/.." && $K datasets version -p aicup2026-go-permove-src \
        -m "rank-028: train.py --resume / --schedule-min (chained 20x128); calib_pool_gids.txt") || exit 1
    ready=0
    for i in $(seq 1 60); do
        sleep 30
        st=$(cd "$(cygpath -u "$TEMP")" && timeout 120 $K datasets status haoping6028/aicup2026-go-permove-src 2>&1 | tail -1)
        say "dataset status: $st"
        case "$st" in *ready*) ready=1; break;; esac
    done
    [ $ready = 1 ] || { say "dataset not ready after 30 min"; exit 1; }
    sleep 30
    say "3. push s1"
    push kernel-d20-s1 || { say "s1 push failed"; exit 1; }
    sleep 120
fi

if [ $n -le 1 ]; then
    say "4. wait for s1"
    wait_kernel $S1
    c1=$?
    mkdir -p $T/s1
    (cd $T/s1 && timeout 1800 $K kernels output haoping6028/$S1 -p . --file-pattern '\.(log|json|txt)$')
    ls -la $T/s1 $T/s1/run
    [ $c1 = 0 ] || { say "s1 did not complete (logs in $T/s1): stopping before s2"; exit 1; }
    grep -q '"complete": false' $T/s1/run/session.json 2>/dev/null \
        || { say "s1 left no resumable run/session.json: stopping before s2"; exit 1; }
    cat $T/s1/run/session.json
fi

if [ $n -le 2 ]; then
    say "5. push s2"
    push kernel-d20-s2 || { say "s2 push failed"; exit 1; }
    sleep 120
fi

if [ $n -le 3 ]; then
    say "6. wait for s2"
    wait_kernel $S2
    c2=$?
    D=$P/data/preds/permove/d20
    mkdir -p $D $T/s2
    (cd $D && timeout 3600 $K kernels output haoping6028/$S2 -p .)
    for f in $S2.log scaling_decision.txt infer_gpu0.log infer_gpu1.log \
             run/train.log run/history.json run/session.json run/choice.json; do
        [ -f $D/$f ] && cp $D/$f $T/s2/$(echo $f | tr / _)
    done
    ls -la $D $D/run $D/feats $D/feats_opp
    [ $c2 = 0 ] || { say "s2 did not complete (output in $D)"; exit 1; }
    if [ -f $D/run/INCOMPLETE.json ] || [ ! -f $D/run/choice.json ]; then
        cp $D/run/INCOMPLETE.json $T/s2/run_INCOMPLETE.json 2>/dev/null
        say "WARNING: s2 finished but the LR schedule did NOT complete (run/INCOMPLETE.json or no run/choice.json):"
        say "the features in $D come from an unfinished model; do not use them as final without a decision"
        exit 3
    fi
    say "chain done: data/preds/permove/d20/{feats,feats_opp}/feat_*.npz"
fi
