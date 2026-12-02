#!/bin/bash -l
#SBATCH --job-name=visionrag-pilot
#SBATCH --partition=ClsGenAI
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=visionrag-pilot-%j.out
#SBATCH --error=visionrag-pilot-%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the VisionRAG project root}"
export PYTHONNOUSERSITE=1
source /apps/anaconda3/etc/profile.d/conda.sh
conda activate "$PWD/.venv"
source scripts/env.sh
export OMP_NUM_THREADS=4
DATA="${VISIONRAG_DATA:-data/energy-full}"
OUTPUT="${VISIONRAG_OUTPUT:-runs/pilot-validation}"
srun nvidia-smi
srun python -m visionrag doctor
echo 'GPU_SMOKE_STARTING'
srun python -m visionrag smoke --output "runs/gpu-smoke-${SLURM_JOB_ID}" --device cuda
echo 'GPU_SMOKE_COMPLETE'
echo 'REAL_DATA_PILOT_STARTING'
srun python -m visionrag suite --data "$DATA" --config configs/pilot.json \
  --output "$OUTPUT" --split validation --device cuda
export VISIONRAG_PILOT_RESULTS="$OUTPUT"
srun python - <<'PY'
import json
import os
from pathlib import Path
root = Path(os.environ['VISIONRAG_PILOT_RESULTS'])
for variant in ['standard', 'hard', 'random']:
    run = json.loads((root / f'{variant}-42' / 'run.json').read_text())
    print(f"TIMING {variant}: {run['completed_steps']} steps, {run['seconds']:.1f}s total, "
          f"{run['seconds_per_step']:.3f}s/step", flush=True)
summary = json.loads((root / 'summary.json').read_text())
if summary.get('status') != 'complete':
    raise SystemExit('Pilot suite did not complete')
PY
echo 'GAIVI_PILOT_COMPLETE'
