#!/bin/bash
#SBATCH --job-name=nk_sweep
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --error=err/%x_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --array=0-14          # 5 settings x 3 train seeds = 15 cells (0..14)

# One array task per (setting, train_seed) cell of configs/sweep_NK.yaml.
# Cell ordering matches run_nk_sweep._cells (settings outer, train_seeds inner).
# If you change the grid, update --array to (n_settings * n_train_seeds - 1).
#
# After the whole array finishes, build the aggregate + figures with:
#   python -m online_schedule_rl.run_nk_sweep --aggregate-only --runs-base runs
#   python -m online_schedule_rl.plotting \
#       --aggregate runs/nk_sweep/aggregate_results.csv \
#       --sweep-dir runs/nk_sweep --outdir runs/nk_sweep/figures
# (e.g. submit a dependent job:  sbatch --dependency=afterok:<ARRAY_JOB_ID> ...)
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

python -m online_schedule_rl.run_nk_sweep \
    --config "$CONFIG" --runs-base "$RUNS_BASE" \
    --task-index "$SLURM_ARRAY_TASK_ID" --skip-existing
