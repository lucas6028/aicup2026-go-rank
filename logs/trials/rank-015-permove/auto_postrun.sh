#!/usr/bin/env bash
# rank-015: wait until the Kaggle run is final; on COMPLETE run postrun.sh (download, calibrate, write
# permove_*.npz, score dev once, check coverage); on ERROR/CANCEL only download the output for diagnosis.
T=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/logs/trials/rank-015-permove
SLUG=aicup2026-go-permove-train
while true; do
    st=$(cd "$(cygpath -u "$TEMP")" && timeout 90 uvx --with six kaggle kernels status haoping6028/$SLUG 2>&1 | tail -1)
    case "$st" in
        *COMPLETE*) echo "$(date '+%H:%M') $st -> postrun"; bash $T/postrun.sh > $T/postrun_stdout.log 2>&1;
                    echo "postrun exit $? $(date '+%H:%M')"; exit 0;;
        *ERROR*|*CANCEL*|*FAIL*) echo "$(date '+%H:%M') $st -> download only";
                    mkdir -p /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/data/preds/permove/full
                    cd /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project/data/preds/permove/full && \
                        timeout 600 uvx --with six kaggle kernels output haoping6028/$SLUG -p . > $T/kaggle_output_download.log 2>&1
                    echo "download exit $?"; exit 2;;
    esac
    sleep 120
done
