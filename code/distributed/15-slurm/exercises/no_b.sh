#!/bin/bash
#SBATCH --job-name=long
#SBATCH --ntasks=1
#SBATCH --time=0:10
#SBATCH --signal=USR1@3
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
# Exercise 4: the signal without B: goes to the job's steps, and this script starts the trainer without srun.
set -euo pipefail
export PORT=29778 STEPS=500 EVERY=100 PACE=0.02
export CKPT="$MINISLURM_ROOT/ckpt.pt"
python steps/train.py &
trainer=$!
trap 'echo "batch shell: warned, telling the trainer"; kill -USR1 "$trainer" 2>/dev/null || true' USR1
code=0
wait "$trainer" || wait "$trainer" || code=$?
echo "trainer exited with code $code"
exit "$code"
