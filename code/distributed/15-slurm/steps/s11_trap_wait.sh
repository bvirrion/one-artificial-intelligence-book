#!/bin/bash
#SBATCH --job-name=long
#SBATCH --ntasks=1
#SBATCH --time=0:10
#SBATCH --signal=B:USR1@3
[ -n "${SLURM_JOB_ID:-}" ] || exec python -m lab.minislurm sbatch --wait "$0"  # run directly, it submits itself
set -euo pipefail  # stop at the first failing command, unset variable or failing pipe, with its exit code
echo "job $SLURM_JOB_ID, restart ${SLURM_RESTART_COUNT:-0}"
export PORT=29771 STEPS=500 EVERY=100 PACE=0.02
export CKPT="$MINISLURM_ROOT/ckpt.pt"  # the stand-in's scratch directory; on a cluster, a shared file system
python steps/train.py &  # in the background, so that the shell is free to run its trap
trainer=$!
trap 'echo "batch shell: warned, telling the trainer"; kill -USR1 "$trainer"' USR1
code=0
wait "$trainer" || wait "$trainer" || code=$?  # a trap ends the first wait early; the second collects the exit
echo "trainer exited with code $code"
exit "$code"
