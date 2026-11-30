#!/usr/bin/env bash
# rank-015/019: one watcher for both runs. Kaggle status every 10 min (prints on change); rank-019 key log lines
# (evals, exits, errors, inference) as they appear. Exits when the Kaggle run is final AND rank-019 is done.
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
T19=$P/logs/trials/rank-019-permove-pc
SEEN=$(mktemp)
last=""
k_done=0
p_done=0
grep -q "PC GPU part done\|lock released" $T19/driver.log 2>/dev/null && p_done=1
n=0
while true; do
    if [ $k_done = 0 ] && [ $((n % 20)) = 0 ]; then
        st=$(cd "$(cygpath -u "$TEMP")" && timeout 90 uvx --with six kaggle kernels status haoping6028/aicup2026-go-permove-train 2>&1 | tail -1)
        if [ "$st" != "$last" ]; then echo "$(date '+%H:%M') kaggle: $st"; last="$st"; fi
        case "$st" in *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) k_done=1;; esac
    fi
    grep -hE "ABORT|eval:|final eval|checkpoint choice|training exit|infer .* exit|PC GPU part done|lock released|Traceback|Error|MemoryError" \
        $T19/driver.log $T19/train_stdout.log 2>/dev/null | cut -c1-230 | while read -r l; do
            if ! grep -qxF "$l" $SEEN; then echo "$l" >> $SEEN; echo "pc: $l"; fi
        done
    grep -q "PC GPU part done\|lock released" $T19/driver.log 2>/dev/null && p_done=1
    if [ $k_done = 1 ] && [ $p_done = 1 ]; then echo "both runs finished"; exit 0; fi
    n=$((n + 1))
    sleep 30
done
