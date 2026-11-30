#!/usr/bin/env bash
# rank-031: after a val-gallery fine-tune finishes: check the pre-registered identity rule, embed, run the calib gate.
#   post_pilot.sh <run folder under data/sid> <base NLL> <gate tag> <val runs for the gate, comma separated>
# Run from Task2_Project.
set -u
RUN=$1; BASE=$2; TAG=$3; RUNS=$4
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
D=data/sid/$RUN
# train.log is appended to by every (resumed) run of the trainer; stderr*.log hold a crash
until grep -qE "^\[.*\] DONE" $D/train.log 2>/dev/null || grep -q "Traceback" $D/stderr*.log 2>/dev/null; do sleep 60; done
if ! grep -qE "^\[.*\] DONE" $D/train.log; then echo "TRAINING FAILED"; tail -5 $D/stderr*.log; exit 1; fi
grep -E "EPOCH|BEST" $D/train.log | tee $T/${RUN}_identity.txt
NLL=$(grep "BEST checkpoint" $D/train.log | tail -1 | sed -E 's/.*s = 0: [0-9.]+ \/ ([0-9.]+) .*/\1/')
PASS=$($PY -c "print(int($BASE - $NLL >= 0.05))")
echo "identity rule: base NLL $BASE, fine-tuned NLL (s = 0) $NLL, pass=$PASS" | tee -a $T/${RUN}_identity.txt
if [ "$PASS" != "1" ]; then echo "IDENTITY RULE NOT MET: stopping before the calib gate"; exit 2; fi
$PY src/sid/infer_sym.py --run $D --syms 1 --sets train_own,train_opp > $T/${RUN}_infer.txt 2>&1 || { echo "INFER FAILED"; tail -5 $T/${RUN}_infer.txt; exit 1; }
echo "$(date +%T) embeddings done"
bash $T/run_gate.sh $TAG $RUNS 2>&1 | tee $T/${TAG}_gate_run.txt
$PY $T/score_a.py set=calib ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_$TAG.npz 2>&1 | grep -v -i warn | tee $T/${TAG}_calib_score.txt
echo "$(date +%T) post_pilot done"
