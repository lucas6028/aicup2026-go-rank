#!/bin/bash
# Wait until permove-train and humansl-calib kernels have a slot (RUNNING or finished), then push the engine kernel,
# retrying every 5 min while Kaggle refuses with 'Maximum batch GPU session count'.
cd "$(dirname "$0")/../.." || exit 1
st() { uvx --with six kaggle kernels status "haoping6028/$1" 2>&1 | tail -1; }
echo "$(date) waiting for permove-train and humansl-calib to start"
until st aicup2026-go-permove-train | grep -q 'RUNNING\|COMPLETE' && st aicup2026-go-humansl-calib | grep -q 'RUNNING\|COMPLETE'; do
  sleep 240
done
echo "$(date) predecessors started; pushing engine kernel"
while true; do
  out=$(uvx --with six kaggle kernels push -p kaggle/engine 2>&1)
  echo "$(date) $out"
  if echo "$out" | grep -q 'successfully pushed'; then break; fi
  sleep 300
done
echo "$(date) pushed"
