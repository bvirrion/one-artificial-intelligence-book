#!/bin/bash
#SBATCH --job-name=tiny
#SBATCH --ntasks=1
#SBATCH --time=1:00
echo "job ${SLURM_JOB_ID:-none} on ${SLURM_JOB_NODELIST:-this machine}, ${SLURM_NTASKS:-1} task(s)"
export PORT=29770 STEPS=100
python steps/train.py
