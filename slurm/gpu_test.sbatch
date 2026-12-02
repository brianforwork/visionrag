#!/bin/bash -l
#SBATCH --job-name=visionrag-check
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --gpus=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=visionrag-gpu-%j.out
#SBATCH --error=visionrag-gpu-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
srun nvidia-smi
srun .venv/bin/python -m visionrag doctor
