#!/bin/bash
#SBATCH --job-name=ppo_schedule
#SBATCH --output=out/%x_%j.out
#SBATCH --error=err/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --account=YOUR_SLURM_ACCOUNT

# ---- edit these placeholders for your cluster ----------------------------
# --partition / --qos / --account above are examples; change as needed.
CONDA_ENV="schedule_rl"
CONFIG="${1:-configs/ppo_equicorr.yaml}"
# --------------------------------------------------------------------------

set -euo pipefail
mkdir -p out err
cd "$SLURM_SUBMIT_DIR"

module load miniconda3 2>/dev/null || module load anaconda3 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate "$CONDA_ENV"

export PYTHONPATH="src:${PYTHONPATH:-}"

RUN_DIR="runs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
python -m online_schedule_rl.train_ppo --config "$CONFIG" --run-dir "$RUN_DIR" "${@:2}"
python -m online_schedule_rl.evaluate \
    --config "${RUN_DIR}/config.yaml" \
    --checkpoint "${RUN_DIR}/ppo_model.pt" \
    --output "${RUN_DIR}/eval.csv"
