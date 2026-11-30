#!/usr/bin/env bash
# rank-029: the PyTorch sources (cnn_v2 x2, permove x2 own + opp, style encoders x2) on the PC GPU.
# R = regression subsets of the Task 2 test set (data/), compared later against the stored products;
# F = the Task 1 test2 games (data/t1test2). Every step is skipped when its output exists. Run from Task2_Project/.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-029-task1-test2-rankprobs
D=data/t1test2
B=$D/bench
stamp() { date '+%Y-%m-%d %H:%M:%S'; }
run() { local out=$1; shift; if [ -f "$out" ]; then echo "$(stamp) skip $out"; return 0; fi
        echo "$(stamp) start $out"; "$@" || { echo "$(stamp) FAILED $out"; exit 1; }; echo "$(stamp) done $out"; }
PM="src/permove/infer.py --set test --use-hd 1 --amp 0 --channels-last 0"
for dd in R F; do
  if [ $dd = R ]; then DIR=data; O=$B; LC="--limit 256"; LP="--max-games 150"; LS="--limit 512"; else DIR=$D; O=$D; LC=""; LP=""; LS=""; fi
  run $O/preds/cnn_v2_test.npz  $PY $T/cnn_infer.py --ckpt data/preds/cnn_v2/run/best.pth  --data-dir $DIR --out $O/preds/cnn_v2_test.npz $LC
  run $O/preds/cnn_v2b_test.npz $PY $T/cnn_infer.py --ckpt data/preds/cnn_v2b/run/best.pth --data-dir $DIR --out $O/preds/cnn_v2b_test.npz $LC
  run $O/permove/full/feat_test.npz     $PY $PM --data-dir $DIR --ckpt data/preds/permove/full/run/model.pt --out $O/permove/full/feat_test.npz $LP
  run $O/permove/full_opp/feat_test.npz $PY $PM --data-dir $DIR --ckpt data/preds/permove/full/run/model.pt --opponent 1 --out $O/permove/full_opp/feat_test.npz $LP
  run $O/permove/pc/feat_test.npz       $PY $PM --data-dir $DIR --ckpt data/preds/permove/pc/model.pt --out $O/permove/pc/feat_test.npz $LP
  run $O/permove/pc_opp/feat_test.npz   $PY $PM --data-dir $DIR --ckpt data/preds/permove/pc/model.pt --opponent 1 --out $O/permove/pc_opp/feat_test.npz $LP
  for r in sid_all_d20 sid_all_w192; do
    run $O/sid/$r/emb_test_opp.npy $PY $T/sid_embed.py --run data/sid/$r --data-dir $DIR --out $O/sid/$r/emb_test_opp.npy $LS
  done
done
echo "$(stamp) TORCH SOURCES DONE"
