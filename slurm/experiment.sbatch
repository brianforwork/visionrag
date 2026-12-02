#!/bin/bash -l
#SBATCH --job-name=visionrag
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --signal=USR1@120
#SBATCH --output=visionrag-%j.out
#SBATCH --error=visionrag-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
source scripts/env.sh
DATA="${VISIONRAG_DATA:-data/energy}"
CONFIG="${VISIONRAG_CONFIG:-configs/full.json}"
OUTPUT="${VISIONRAG_OUTPUT:-runs/full-validation}"
SPLIT="${VISIONRAG_SPLIT:-validation}"
# Re-submit the same command/output to resume safely. Slurm may restart preempted jobs.
srun .venv/bin/python -m visionrag suite --data "$DATA" --config "$CONFIG" \
  --output "$OUTPUT" --split "$SPLIT" --device cuda
