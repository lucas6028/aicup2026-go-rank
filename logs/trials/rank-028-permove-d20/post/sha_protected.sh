#!/usr/bin/env bash
# rank-028 post: SHA-256 of every file the post-run pipeline must never change (frozen stack products, the per-move
# contract files and their sources, direction-A files, the uploaded submissions). Sorted by path.
#   bash logs/trials/rank-028-permove-d20/post/sha_protected.sh [EXCLUDE] > <out.txt>
# EXCLUDE (default d20dry): paths containing it are left out, i.e. the products of the run being checked (on
# 2026-11-22 pass d20, so the new permove_d20_* / *_d20.npz files do not enter the before/after comparison).
set -eu
EXCL=${1:-d20dry}
P=/c/Users/ttsh1/code/ai-cup/aicup2026-go/Task2_Project
cd $P
ls -1 data/stack/oof_ord_tau__cnn-humansl-engine8-permove-permove_opp-hand-spread8.npz data/stack/partial_*.npz \
    data/stack/final_*.npz data/stack/test_qlogp_*.npz \
    data/oppid/stack_dev2calib.npz data/oppid/idc_final_qlogp_test_20261111_idc_allgal.npz \
    data/oppid/xdev/LL_dev_e2dp.npz data/oppid/val/LL_calib_e2dp.npz data/oppid/all/LL_test_e2dp.npz \
    data/preds/permove/*.npz data/preds/permove/*.json \
    data/preds/permove/full/feats/feat_*.npz data/preds/permove/full_opp/feat_*.npz \
    logs/submissions/*.csv 2>/dev/null | grep -v -- "$EXCL" | sort | xargs sha256sum
