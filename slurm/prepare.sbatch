#!/bin/bash -l
#SBATCH --job-name=visionrag-data
#SBATCH --partition=ClsGenAI
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=visionrag-data-%j.out
#SBATCH --error=visionrag-data-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
export PYTHONNOUSERSITE=1
source /apps/anaconda3/etc/profile.d/conda.sh
conda activate "$PWD/.venv"
source scripts/env.sh
export OMP_THREAD_LIMIT=1
export OMP_NUM_THREADS=1
srun python -m visionrag prepare-vidore --output data/energy-full --ocr tesseract \
  --workers "${SLURM_CPUS_PER_TASK:-32}" \
  --train-cap 2000 --validation-cap 300 --test-cap 500
srun python -m visionrag validate --data data/energy-full
echo 'GAIVI_DATA_PREPARATION_COMPLETE'
