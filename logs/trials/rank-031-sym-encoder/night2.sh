#!/usr/bin/env bash
# rank-031: what follows the calib gate (pre-registered in notes.md sections 3, 5 and 5b). Replaces night.sh (never ran
# past its wait) to add the 8-symmetry query variant S1t.
#   S1 gate (post_pilot.sh) -> 8-symmetry embeddings of the val config's query and fit sides -> S1t gate
#   -> the passing variant with the lower calib CE -> leave-dev-out member + dev read 9 -> all-players member + candidate
#   -> leave-holdout-out member (label-free products only; the holdout READ is a separate manual step).
# Run from Task2_Project, detached. Everything is logged under logs/trials/rank-031-sym-encoder/.
set -u
PY="/c/Users/ttsh1/code/ai-cup/ai-cup-go/.venv/Scripts/python.exe -X utf8"
T=logs/trials/rank-031-sym-encoder
D=data/sid/sid_val_d20_sym
until grep -qE "post_pilot done|NOT MET|FAILED|^FAIL " $T/post_pilot_r31s1.log 2>/dev/null; do sleep 60; done
if ! grep -q "post_pilot done" $T/post_pilot_r31s1.log; then echo "$(date '+%m-%d %T') post_pilot did not finish cleanly: stopping"; exit 1; fi
$PY $T/gate_decide.py r31s1 | tee $T/r31s1_gate_decision.txt

echo "$(date '+%m-%d %T') 8-symmetry embeddings: held-out own sides (identity fit) and query sides of config val"
CUDA_VISIBLE_DEVICES="" $PY $T/query_rows.py val > $T/sid_val_d20_sym_query_rows.txt 2>&1 || { echo "QUERY ROWS FAILED"; exit 1; }
$PY src/sid/infer_sym.py --run $D --syms 8 --sets train_own --own-rows $D/val_gids.npy --update > $T/sid_val_d20_sym_infer_tta_own.txt 2>&1 || { echo "TTA own FAILED"; exit 1; }
$PY src/sid/infer_sym.py --run $D --syms 8 --sets train_opp --opp-rows data/oppid/val/query_rows.npy --update > $T/sid_val_d20_sym_infer_tta_opp.txt 2>&1 || { echo "TTA opp FAILED"; exit 1; }
date > $D/tta8_query.done
bash $T/run_gate.sh r31s1t sid_val_d20_sym,sid_val_w192 2>&1 | tee $T/r31s1t_gate_run.txt
$PY $T/score_a.py set=calib ref=data/oppid/val/LL_calib_e2dp.npz data/oppid/val/LL_calib_r31s1t.npz data/oppid/val/LL_calib_r31s1.npz 2>&1 | grep -v -i warn | tee $T/r31s1t_calib_score.txt
$PY $T/gate_decide.py r31s1t | tee $T/r31s1t_gate_decision.txt

TAG=$($PY - <<'EOF'
import re
best = None
for tag in ('r31s1', 'r31s1t'):
    try:
        t = open('logs/trials/rank-031-sym-encoder/%s_gate_decision.txt' % tag).read()
    except OSError:
        continue
    m = re.search(r'expected score ([0-9.]+) .*CE ([0-9.]+) .*-> (PASS|FAIL)', t)
    if m and m.group(3) == 'PASS' and (best is None or float(m.group(2)) < best[0]):
        best = (float(m.group(2)), tag)
print(best[1] if best else 'NONE')
EOF
)
echo "$(date '+%m-%d %T') chosen variant: $TAG" | tee $T/chosen_variant.txt
if [ "$TAG" = "NONE" ]; then echo "no variant passed the calib gate: stopping (nothing else is run)"; exit 3; fi
if [ "$TAG" = "r31s1t" ]; then export TTA=1; else export TTA=0; fi

bash $T/member_chain2.sh xdev $TAG sid_xdev_d20_sym sid_xdev_d20 sid_xdev_w192 || { echo "xdev chain failed"; exit 1; }
echo "$(date '+%m-%d %T') DEV READ 9 (pre-registered): C6 with direction A = $TAG"
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $TAG dev 2>&1 | grep -v -i warn | tee $T/dev_read_9_${TAG}.txt

bash $T/member_chain2.sh all $TAG sid_all_d20_sym sid_all_d20 sid_all_w192 || { echo "all chain failed"; exit 1; }
CUDA_VISIBLE_DEVICES="" $PY $T/r31.py $TAG test 20261120_${TAG}_c6 2>&1 | grep -v -i warn | tee $T/${TAG}_candidate.txt

bash $T/member_chain2.sh xho $TAG sid_xho_d20_sym sid_xho_d20 sid_xho_w192 || { echo "xho chain failed"; exit 1; }
echo "$(date '+%m-%d %T') night chain done (holdout NOT read)"
