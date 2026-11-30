#!/usr/bin/env bash
# rank-031, from 2026-11-19 16:30 (notes.md section 6): second member, S2 gate in C6's form, then the leave-out members,
# dev read 9, the candidate, and the label-free holdout products. Sequential on the PC. Run from Task2_Project, detached.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
D=data/sid/sid_val_d20_sym
say() { echo "$(date '+%m-%d %T') $*"; }

# 0. the 8-symmetry rows of S1t are put back to one pass (S1t gave nothing; every later product is one-pass)
if [ -e $D/tta8_query.done ]; then
  $PY src/sid/infer_sym.py --run $D --syms 1 --sets train_own --own-rows $D/val_gids.npy --update > $T/sid_val_d20_sym_infer_restore_own.txt 2>&1 || { say "restore own FAILED"; exit 1; }
  $PY src/sid/infer_sym.py --run $D --syms 1 --sets train_opp --opp-rows data/oppid/val/query_rows.npy --update > $T/sid_val_d20_sym_infer_restore_opp.txt 2>&1 || { say "restore opp FAILED"; exit 1; }
  mv $D/tta8_query.done $D/tta8_query.undone
  say "one-pass rows restored in $D"
fi

# 1. second member on the validation gallery, 2. S2 fit and calib scores (both forms)
bash $T/member.sh val sid_val_w192_sym sid_val_w192 || { say "val w192 member failed"; exit 1; }
bash $T/run_gate.sh r31s2 sid_val_d20_sym,sid_val_w192_sym 2>&1 | tee $T/r31s2_gate_run.txt
CUDA_VISIBLE_DEVICES="" $PY $T/score_a.py set=calib ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_r31s2.npz 2>&1 | grep -v -i warn | tee $T/r31s2_calib_score.txt
CUDA_VISIBLE_DEVICES="" $PY $T/score_w.py ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_r31s1.npz data/oppid/val/LL_calib_r31s2.npz 2>&1 | grep -v -i warn | tee $T/r31s2_calib_score_w.txt

# 3. the composition that goes on (rule of notes.md section 6): S2 if its calib CE (in-sample weights) is below S1's, else S1;
#    it must beat e2dp by at least one paired standard error in that form, else stop.
TAG=$($PY - <<'PYEOF'
import re
t = open('logs/trials/rank-031-sym-encoder/r31s2_calib_score_w.txt').read()
r = {}
for tag in ('r31s1', 'r31s2'):
    m = re.search(r'LL_calib_%s\.npz\s+w \([0-9.]+, [0-9.]+\) CE ([0-9.]+) score ([0-9.]+) .*paired ([+-][0-9.]+) \+- ([0-9.]+)' % tag, t)
    if m:
        r[tag] = (float(m.group(1)), float(m.group(3)), float(m.group(4)))
if not r:
    print('NONE')
else:
    tag = min(r, key=lambda k: r[k][0])
    print(tag if r[tag][1] >= r[tag][2] else 'NONE')
PYEOF
)
say "composition that goes on: $TAG" | tee $T/chosen_composition.txt
if [ "$TAG" = "NONE" ]; then say "no composition beats e2dp by one paired SE on calib: stopping"; exit 3; fi
if [ "$TAG" = "r31s2" ]; then W=_sym; else W=""; fi

# 4. leave-dev-out members, direction A, DEV READ 9
bash $T/member.sh xdev sid_xdev_d20_sym sid_xdev_d20 || { say "xdev d20 failed"; exit 1; }
if [ -n "$W" ]; then bash $T/member.sh xdev sid_xdev_w192_sym sid_xdev_w192 || { say "xdev w192 failed"; exit 1; }; fi
bash $T/apply.sh xdev $TAG sid_xdev_d20_sym,sid_xdev_w192$W || { say "xdev apply failed"; exit 1; }
say "DEV READ 9 (pre-registered): C6 with direction A = $TAG"
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $TAG dev 2>&1 | grep -v -i warn | tee $T/dev_read_9_${TAG}.txt

# 5. all-players members, candidate
bash $T/member.sh all sid_all_d20_sym sid_all_d20 || { say "all d20 failed"; exit 1; }
if [ -n "$W" ]; then bash $T/member.sh all sid_all_w192_sym sid_all_w192 || { say "all w192 failed"; exit 1; }; fi
bash $T/apply.sh all $TAG sid_all_d20_sym,sid_all_w192$W || { say "all apply failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $TAG test 20261120_${TAG}_c6 2>&1 | grep -v -i warn | tee $T/${TAG}_candidate.txt

# 6. leave-holdout-out members and label-free evidence (the holdout READ is a separate manual step)
bash $T/member.sh xho sid_xho_d20_sym sid_xho_d20 || { say "xho d20 failed"; exit 1; }
if [ -n "$W" ]; then bash $T/member.sh xho sid_xho_w192_sym sid_xho_w192 || { say "xho w192 failed"; exit 1; }; fi
bash $T/apply.sh xho $TAG sid_xho_d20_sym,sid_xho_w192$W || { say "xho apply failed"; exit 1; }
say "night3 chain done (holdout NOT read)"
