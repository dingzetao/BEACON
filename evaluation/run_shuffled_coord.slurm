#!/bin/bash
# Optional scheduler template. Set the partition for your cluster before submitting.
#SBATCH --job-name=beacon_shuffle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
# #SBATCH --partition=gpu

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs
python -m evaluation.shuffled_coord --niche both --epochs 300
