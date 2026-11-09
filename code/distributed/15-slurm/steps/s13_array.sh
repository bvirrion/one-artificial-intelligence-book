#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --ntasks=1
#SBATCH --time=0:30
#SBATCH --array=0-3%2
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
set -euo pipefail
rates=(1e-3 3e-3 1e-2 3e-2)
export LR=${rates[$SLURM_ARRAY_TASK_ID]} PORT=$((29772 + SLURM_ARRAY_TASK_ID)) STEPS=100
echo "array job $SLURM_ARRAY_JOB_ID, task $SLURM_ARRAY_TASK_ID (job $SLURM_JOB_ID): learning rate $LR"
python steps/train.py | tail -n 1
