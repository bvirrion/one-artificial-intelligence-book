#!/bin/bash
#SBATCH --job-name=tiny
#SBATCH --ntasks=1
#SBATCH --time=1:00
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
echo "job ${SLURM_JOB_ID:-none} on ${SLURM_JOB_NODELIST:-this machine}, ${SLURM_NTASKS:-1} task(s)"
for v in SLURM_JOB_ID SLURM_JOB_NAME SLURM_NTASKS SLURM_NNODES SLURM_JOB_NODELIST SLURM_PROCID; do
  echo "  $v=${!v:-(not set)}"
done
export PORT=29770 STEPS=100
python steps/train.py
