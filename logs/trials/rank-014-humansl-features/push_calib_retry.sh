#!/bin/bash
# retry-push the calib kernel until Kaggle accepts it (2 concurrent GPU sessions max), then wait for completion
cd /c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
PY=C:/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe
until out=$(cd kaggle && uvx --with six kaggle kernels push -p humansl_calib 2>&1); echo "$(date +%T) $out" | tail -2; echo "$out" | grep -q "successfully pushed"; do sleep 300; done
echo PUSHED $(date +%T)
until uvx --with six kaggle kernels status haoping6028/aicup2026-go-humansl-calib 2>&1 | grep -q -E "COMPLETE|ERROR|CANCEL"; do sleep 120; done
uvx --with six kaggle kernels status haoping6028/aicup2026-go-humansl-calib 2>&1 | tail -1
echo FIN $(date +%T)
