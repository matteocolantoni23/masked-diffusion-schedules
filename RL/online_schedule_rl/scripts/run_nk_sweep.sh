#!/bin/bash
# Run the full (N, K) sweep locally, then build the sweep figures + summary.
# Usage: scripts/run_nk_sweep.sh [config] [runs_base]
#   config    sweep YAML (default configs/sweep_NK.yaml)
#   runs_base base dir for runs (default runs)
# Pass extra flags to the runner via SWEEP_ARGS, e.g.
#   SWEEP_ARGS="--skip-existing" scripts/run_nk_sweep.sh
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="src:${PYTHONPATH:-}"
CONFIG="${1:-configs/sweep_NK.yaml}"
RUNS_BASE="${2:-runs}"
SWEEP_DIR="${RUNS_BASE}/nk_sweep"

python -m online_schedule_rl.run_nk_sweep \
    --config "$CONFIG" --runs-base "$RUNS_BASE" ${SWEEP_ARGS:-}

python -m online_schedule_rl.plotting \
    --aggregate "${SWEEP_DIR}/aggregate_results.csv" \
    --sweep-dir "$SWEEP_DIR" \
    --outdir "${SWEEP_DIR}/figures"

echo "Sweep done. Figures + summary_table.csv in ${SWEEP_DIR}/figures"
