#!/usr/bin/env bash
# rank-032: start the two approved Kaggle runs once the weekly quota has reset (2026-11-21 08:00 local).
# Waits until 2026-11-21 08:05, starts the per-move chain (own log), ten minutes later the humanSL-opp run.
# Run from Task2_Project, detached.
set -u
T=logs/trials/rank-032-stack-v2
until [ "$(date +%Y%m%d%H%M)" -ge 202611210805 ]; do sleep 60; done
echo "$(date '+%m-%d %T') starting the per-move chain"
bash $T/kaggle_1121.sh chain > $T/kaggle_chain.log 2>&1 &
sleep 600
echo "$(date '+%m-%d %T') starting humansl_opp"
bash $T/kaggle_1121.sh hsl > $T/kaggle_hsl.log 2>&1
echo "$(date '+%m-%d %T') humansl_opp branch returned"
wait
echo "$(date '+%m-%d %T') chain branch returned"
