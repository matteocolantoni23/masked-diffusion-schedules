#!/bin/bash
# Train PPO locally with the main config.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="src:${PYTHONPATH:-}"
CONFIG="${1:-configs/ppo_equicorr.yaml}"

python -m online_schedule_rl.train_ppo --config "$CONFIG" "${@:2}"
