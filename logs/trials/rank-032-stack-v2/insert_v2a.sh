#!/usr/bin/env bash
# rank-032, 2026-11-19 22:35: between two encoder jobs of rank-031's night4.sh (stopped after the leave-dev-out w192
# member's training; its embedding job is left to finish): the opponent-side CNN inference (GPU, about 15 min), the
# v2a stack refit (CPU, GPU idle), then night4.sh again (member.sh skips what is done).
# Run from Task2_Project, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
T32=logs/trials/rank-032-stack-v2
say() { echo "$(date '+%m-%d %T') $*"; }
until grep -q "\] done" $T/sid_xdev_w192_sym_infer.txt 2>/dev/null; do sleep 20; done
sleep 10
say "embeddings of sid_xdev_w192_sym done; opponent-side CNN inference"
ok=1
$PY src/cnn_v2/infer_opp.py --ckpt data/preds/cnn_v2/run/best.pth --name cnn_v2_opp --out data/preds/cnn_v2 > $T32/cnn_v2_opp_infer.txt 2>&1 || { say "cnn_v2_opp FAILED"; ok=0; }
$PY src/cnn_v2/infer_opp.py --ckpt data/preds/cnn_v2b/run/best.pth --name cnn_v2b_opp --out data/preds/cnn_v2b > $T32/cnn_v2b_opp_infer.txt 2>&1 || { say "cnn_v2b_opp FAILED"; ok=0; }
if [ $ok = 1 ]; then
  say "v2a stack refit (features, devcv, final, dev2calib, holdout file)"
  bash $T32/refit2.sh v2a all > $T32/v2a_refit_all.log 2>&1 && say "v2a refit done" || say "v2a refit FAILED (see v2a_refit_all.log)"
fi
say "back to the encoder chain (night4.sh)"
bash $T/night4.sh >> $T/night4.log 2>> $T/night4.err
say "insert_v2a.sh: night4.sh returned"
