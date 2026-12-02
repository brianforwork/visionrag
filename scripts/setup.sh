#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${VISIONRAG_PYTHON:-python3}" -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
source scripts/env.sh
.venv/bin/python -m visionrag doctor
