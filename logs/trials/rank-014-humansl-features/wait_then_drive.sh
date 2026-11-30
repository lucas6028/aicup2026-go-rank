#!/bin/bash
# wait until permove has held and released the GPU lock (or 11:30 passes), then run the driver
cd /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
seen=0
while true; do
  if [ -f logs/team/gpu.lock/owner.txt ] && grep -q '^permove' logs/team/gpu.lock/owner.txt; then seen=1; fi
  if [ $seen = 1 ] && [ ! -d logs/team/gpu.lock ]; then break; fi
  [ "$(date +%H%M)" -ge 1130 ] && [ ! -d logs/team/gpu.lock ] && break
  sleep 20
done
exec logs/trials/rank-014-humansl-features/drive.sh test
