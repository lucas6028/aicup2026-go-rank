#!/usr/bin/env bash
# rank-031: fine-tune one base encoder with train_sym.py (the pilot's recipe) and embed every side with one pass.
#   member3.sh <cfg: val|xdev|all|xho> <new run> <base run> <init seed of the base run> [extra train_sym.py arguments]
# (member2.sh with the seed as an argument: the 10 x 128 base families use seed 2026 or 7; held-out split seed 2026 for all.) Resumable (train.log DONE marker, embedding files). Identity only.
set -u
CFG=$1; RUN=$2; BASE=$3; SEED=$4; shift 4
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
D=data/sid/$RUN
case $CFG in
  val)  MODE=""; SETS="train_own,train_opp";;
  xdev) MODE="--exclude-parts dev"; SETS="train_own,train_opp";;
  xho)  MODE="--exclude-parts holdout"; SETS="train_own,train_opp";;
  all)  MODE="--all-players"; SETS="train_own,train_opp,test_own,test_opp";;
  *) echo "unknown cfg $CFG"; exit 1;;
esac
ARCH=$($PY -c "import torch; c=torch.load('data/sid/$BASE/best.pth', map_location='cpu', weights_only=False)['cfg']; print('--ch %d --blocks %d' % (c['ch'], c['blocks']))")
mkdir -p $D
if ! grep -qE "^\[.*\] DONE" $D/train.log 2>/dev/null; then
  echo "$(date '+%m-%d %T') $RUN: training ($MODE $ARCH $*)"
  $PY src/sid/train_sym.py --out $D --init data/sid/$BASE/best.pth $MODE $ARCH --seed $SEED --split-seed 2026 --crop 0.5 --epochs 5 --lr 3e-4 --resume "$@" \
      >> $D/stdout_chain.log 2>> $D/stderr_chain.log || { echo "TRAIN FAILED $RUN"; tail -5 $D/stderr_chain.log; exit 1; }
fi
grep -E "EPOCH|BEST|DONE" $D/train.log | tee $T/${RUN}_identity.txt
if [ ! -e $D/emb_train_opp.npy ] || { [ $CFG = all ] && [ ! -e $D/emb_test_opp.npy ]; }; then
  echo "$(date '+%m-%d %T') $RUN: embeddings ($SETS)"
  $PY src/sid/infer_sym.py --run $D --syms 1 --sets $SETS > $T/${RUN}_infer.txt 2>&1 || { echo "INFER FAILED $RUN"; tail -5 $T/${RUN}_infer.txt; exit 1; }
fi
echo "$(date '+%m-%d %T') member $RUN done"
