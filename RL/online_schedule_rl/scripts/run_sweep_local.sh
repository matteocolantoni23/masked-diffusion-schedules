#!/bin/bash
# Local sweep over (K, n_obs, seed): one train + eval run per combination.
# Edit the arrays below or rely on the defaults that mirror configs/sweep.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="src:${PYTHONPATH:-}"
CONFIG="${1:-configs/ppo_equicorr.yaml}"

K_VALUES=(${K_VALUES:-4 8 16})
NOBS_VALUES=(${NOBS_VALUES:-25 100 400})
SEEDS=(${SEEDS:-0 1 2})

SWEEP_ROOT="runs/sweep_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SWEEP_ROOT"
echo "Sweep root: $SWEEP_ROOT"

for K in "${K_VALUES[@]}"; do
  for NOBS in "${NOBS_VALUES[@]}"; do
    for SEED in "${SEEDS[@]}"; do
      RUN_DIR="${SWEEP_ROOT}/K${K}_n${NOBS}_s${SEED}"
      echo "=== train K=$K n_obs=$NOBS seed=$SEED -> $RUN_DIR ==="
      python -m online_schedule_rl.train_ppo \
        --config "$CONFIG" --run-dir "$RUN_DIR" \
        --set K="$K" --set n_obs="$NOBS" --set seed="$SEED"

      python -m online_schedule_rl.evaluate \
        --config "${RUN_DIR}/config.yaml" \
        --checkpoint "${RUN_DIR}/ppo_model.pt" \
        --output "${RUN_DIR}/eval.csv"
    done
  done
done

echo "Sweep complete. Combine the per-run eval.csv files for analysis."
