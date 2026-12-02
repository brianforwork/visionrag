#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
# Large torch/CUDA wheels can exhaust a compute node's default /tmp.
# Use a project-owned location and avoid an additional pip wheel-cache copy.
# This still requires sufficient personal quota on the project filesystem.
export TMPDIR="${VISIONRAG_TMPDIR:-$PWD/.cache/install-tmp}"
mkdir -p "$TMPDIR"
export PIP_NO_CACHE_DIR=1
echo "Installation temporary directory: $TMPDIR"
df -h "$PWD" "$TMPDIR" /tmp
source /apps/anaconda3/etc/profile.d/conda.sh
if [[ -d .venv && ! -d .venv/conda-meta ]]; then
  echo 'Existing .venv is not a Conda environment. Transfer source without the Mac .venv.' >&2
  exit 1
fi
if [[ -f .venv/conda-meta/history ]]; then
  conda install --prefix "$PWD/.venv" --override-channels -c conda-forge python=3.11 pip tesseract -y
else
  conda create --prefix "$PWD/.venv" --override-channels -c conda-forge python=3.11 pip tesseract -y
fi
conda activate "$PWD/.venv"
source scripts/env.sh
python -m pip install --no-cache-dir -e '.[dev]'
python -m pip check
tesseract --version
python - <<'PY'
import subprocess
languages = subprocess.check_output(['tesseract', '--list-langs'], text=True)
print(languages)
if 'eng' not in languages.split():
    raise SystemExit('English Tesseract language data is missing')
PY
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -m pytest -q
python -m visionrag doctor
python -m pip freeze --exclude-editable > requirements-gaivi.lock.txt
echo 'GAIVI_SETUP_COMPLETE'
