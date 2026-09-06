#!/bin/bash
# Evaluate a trained PPO checkpoint against the baselines and plot results.
# Usage: scripts/run_eval.sh <run_dir> [config]
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="src:${PYTHONPATH:-}"
RUN_DIR="${1:?usage: run_eval.sh <run_dir> [config]}"
CONFIG="${2:-${RUN_DIR}/config.yaml}"
CKPT="${RUN_DIR}/ppo_model.pt"
OUT="${RUN_DIR}/eval.csv"

python -m online_schedule_rl.evaluate \
    --config "$CONFIG" --checkpoint "$CKPT" --output "$OUT"

python -m online_schedule_rl.plotting \
    --eval "$OUT" \
    --curve "${RUN_DIR}/learning_curve.csv" \
    --outdir "${RUN_DIR}/figures"
