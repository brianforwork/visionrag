#!/bin/bash -l
#SBATCH --job-name=visionrag-test
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=visionrag-test-%j.out
#SBATCH --error=visionrag-test-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
source scripts/env.sh
srun .venv/bin/python -m visionrag finalize \
  --data "${VISIONRAG_DATA:-data/energy}" \
  --trained-suite "${VISIONRAG_TRAINED_SUITE:-runs/full-validation}" \
  --output "${VISIONRAG_OUTPUT:-runs/final-test}" --device cuda
