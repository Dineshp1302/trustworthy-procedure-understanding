#!/bin/bash
#SBATCH --job-name=proctrust
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out

# Usage: sbatch slurm/train.sbatch <model> <target> [extra args]
#   e.g. sbatch slurm/train.sbatch gru verb --epochs 20
# Needs PyTorch built for CUDA <= 12.8 (Explorer GPU driver 570).
MODEL=${1:-gru}
TARGET=${2:-verb}
shift 2 2>/dev/null

cd /scratch/pradhan.din/trans/proctrust
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv || echo "no GPU visible"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu ok:', torch.cuda.is_available())"

python -u scripts/train_segmentation.py --model "$MODEL" --target "$TARGET" "$@"
status=$?
echo "Finished at $(date) (exit code $status)"
exit $status
