#!/bin/bash
#SBATCH --job-name=ddp
#SBATCH --ntasks=4
#SBATCH --time=0:10
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
echo "job ${SLURM_JOB_ID:-none} on ${SLURM_JOB_NODELIST:-this machine}, ${SLURM_NTASKS:-1} task(s)"
export PORT=29770 STEPS=100
for i in 1 2 3 4; do
  python steps/train.py 2>&1 | tail -n 1 &  # four copies, started by hand
done
wait
