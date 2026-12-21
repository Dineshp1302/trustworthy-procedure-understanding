#!/bin/bash
#SBATCH --job-name=proctrust-run
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Run any command on a GPU node, e.g.
#   sbatch slurm/run.sbatch python scripts/robustness.py --names seg_verb_gru_s1
cd /scratch/pradhan.din/trans/proctrust
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) at $(date): $*"
"$@"
status=$?
echo "Finished at $(date) (exit code $status)"
exit $status
