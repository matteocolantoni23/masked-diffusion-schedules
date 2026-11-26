#!/bin/bash
#SBATCH --job-name=ppo_sweep
#SBATCH --output=out/%x_%A_%a.out
#SBATCH --error=err/%x_%A_%a.err
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --partition=stud
#SBATCH --qos=stud
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --array=0-26          # 3 K-values x 3 n_obs x 3 seeds = 27 jobs (0..26)

# ---- edit these placeholders for your cluster ----------------------------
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

# Map SLURM_ARRAY_TASK_ID to a (K, n_obs, seed) combination.
K_VALUES=(4 8 16)
NOBS_VALUES=(25 100 400)
SEEDS=(0 1 2)

idx=$SLURM_ARRAY_TASK_ID
n_seed=${#SEEDS[@]}
n_nobs=${#NOBS_VALUES[@]}

seed=${SEEDS[$(( idx % n_seed ))]}
nobs=${NOBS_VALUES[$(( (idx / n_seed) % n_nobs ))]}
K=${K_VALUES[$(( idx / (n_seed * n_nobs) ))]}

RUN_DIR="runs/sweep/K${K}_n${nobs}_s${seed}_${SLURM_ARRAY_JOB_ID}"
echo "task $idx -> K=$K n_obs=$nobs seed=$seed"

python -m online_schedule_rl.train_ppo \
    --config "$CONFIG" --run-dir "$RUN_DIR" \
    --set K="$K" --set n_obs="$nobs" --set seed="$seed"

python -m online_schedule_rl.evaluate \
    --config "${RUN_DIR}/config.yaml" \
    --checkpoint "${RUN_DIR}/ppo_model.pt" \
    --output "${RUN_DIR}/eval.csv"
