#!/bin/bash
#SBATCH --job-name=nk_sweep
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --account=YOUR_SLURM_ACCOUNT

# Run the whole (N, K) sweep in one job (all settings x seeds, sequentially),
# then build the sweep figures and summary table.
# ---- edit these placeholders for your cluster ----------------------------
CONDA_ENV="schedule_rl"
CONFIG="${1:-configs/sweep_NK.yaml}"
RUNS_BASE="${2:-runs}"
# --------------------------------------------------------------------------

set -euo pipefail
mkdir -p out err
cd "$SLURM_SUBMIT_DIR"

module load miniconda3 2>/dev/null || module load anaconda3 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

export PYTHONPATH="src:${PYTHONPATH:-}"
SWEEP_DIR="${RUNS_BASE}/nk_sweep"

python -m online_schedule_rl.run_nk_sweep \
    --config "$CONFIG" --runs-base "$RUNS_BASE" --skip-existing

python -m online_schedule_rl.plotting \
    --aggregate "${SWEEP_DIR}/aggregate_results.csv" \
    --sweep-dir "$SWEEP_DIR" \
    --outdir "${SWEEP_DIR}/figures"
