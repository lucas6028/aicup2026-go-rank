#!/bin/bash
# usage: drive.sh <split> ; loops 25-min sessions under the PC GPU lock until the output npz exists
cd /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=C:/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
S=$1; OUT=data/humansl/humansl_$S.npz
LOCK=logs/team/gpu.lock
while [ ! -f $OUT ]; do
  until mkdir $LOCK 2>/dev/null; do sleep 30; done
  echo "humansl | $(date '+%F %T') | $(date -d '+30 min' '+%T') | humanSL $S chunk" > $LOCK/owner.txt
  echo "$(date '+%T') lock taken ($S)"
  $PY -X utf8 src/humansl_feats.py --split $S --max-minutes 25 2>&1 | tail -n 60
  rc=${PIPESTATUS[0]}
  rm -f $LOCK/owner.txt; rmdir $LOCK
  echo "$(date '+%T') lock released rc=$rc"
  [ $rc -ne 0 ] && exit $rc
  sleep 45   # let a queued pilot grab the lock
done
echo DONE $S
