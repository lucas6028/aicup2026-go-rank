#!/usr/bin/env bash
# rank-029: the two KataGo sources of the frozen stack for the Task 1 test2 games (PC GPU, ~15 h).
#   humanSL (own moves, 6 profiles x 20 moves; rank-014 recipe) -> data/t1test2/humansl/humansl_test.npz
#   engine8 (kata1-b18, maxVisits 8, own + opp windows; rank-018 L1 recipe) -> data/t1test2/engine8/engine8_test(_moves).npz
# Both scripts resume from their .partial.npz after a stop: just run this again. Run from Task2_Project/.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
D=$PWD/data/t1test2
T=logs/trials/rank-029-task1-test2-rankprobs
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
if [ ! -f $D/humansl/humansl_test.npz ]; then
  echo "$(stamp) humanSL start"
  HUMANSL_DATA=$D $PY src/humansl_feats.py --split test --out $D/humansl/humansl_test.npz || { echo "$(stamp) humanSL FAILED"; exit 1; }
  [ -f $D/humansl/humansl_test.npz ] || { echo "$(stamp) humanSL stopped before the end (rerun to resume)"; exit 1; }
  echo "$(stamp) humanSL done"
fi
export ENGINE_DATA=$D ENGINE_KATAGO=$PWD/ext/katago/bin/katago.exe \
       ENGINE_MODEL=$PWD/ext/katago/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz ENGINE_CFG=$D/engine8/engine8_pc.cfg
if [ ! -f $D/engine8/run/engine8_test_run.npz ]; then
  echo "$(stamp) engine8 start"
  mkdir -p $D/engine8/run
  $PY src/engine_feats.py run --split test --visits 8 --min-eps 0 --chunk-evals 40000 --gate --assume-eps 25 \
      --out $D/engine8/run/engine8_test_run.npz || { echo "$(stamp) engine8 FAILED or stopped (rerun to resume)"; exit 1; }
  echo "$(stamp) engine8 done"
fi
if [ ! -f $D/engine8/engine8_test_moves.npz ]; then
  $PY src/engine_feats.py merge --split test --out $D/engine8/engine8_test.npz $D/engine8/run/engine8_test_run.npz || exit 1
fi
echo "$(stamp) CHAIN DONE"
