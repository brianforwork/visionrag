#!/bin/bash -l
#SBATCH --job-name=visionrag-setup
#SBATCH --partition=ClsGenAI
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=visionrag-setup-%j.out
#SBATCH --error=visionrag-setup-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
srun bash scripts/setup_gaivi.sh
