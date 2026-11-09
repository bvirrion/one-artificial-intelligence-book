#!/bin/bash
#SBATCH --job-name=ddp
#SBATCH --ntasks=4
#SBATCH --time=0:30
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
set -euo pipefail  # stop at the first failing command, unset variable or failing pipe, with its exit code
echo "job ${SLURM_JOB_ID:-none} on ${SLURM_JOB_NODELIST:-this machine}, ${SLURM_NTASKS:-1} task(s)"
echo "rank 0 is on $(python -m lab.minislurm hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export PORT=29770 STEPS=100 CRASH_AT=60
python -m lab.minislurm srun python steps/train.py  # one task per slot, each with its SLURM_PROCID
echo "done"
