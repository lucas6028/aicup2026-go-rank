#!/usr/bin/env bash
# rank-015: poll the running Kaggle kernel's status (the CLI gives no logs for a running script kernel), print one
# line when the status changes and exit when it is final.
#   bash logs/trials/rank-015-permove/watch_kernel.sh [slug] [poll_seconds]
SLUG=${1:-aicup2026-go-permove-train}
POLL=${2:-900}
cd "$(cygpath -u "$TEMP")"
last=""
while true; do
    st=$(timeout 90 uvx --with six kaggle kernels status haoping6028/$SLUG 2>&1 | tail -1)
    case "$st" in
        *RUNNING*|*QUEUED*|*COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) ;;
        *) st="(status query failed: $st)";;
    esac
    if [ "$st" != "$last" ]; then echo "$(date '+%H:%M') $st"; last="$st"; fi
    case "$st" in
        *COMPLETE*|*ERROR*|*CANCEL*|*FAIL*) exit 0;;
    esac
    sleep $POLL
done
