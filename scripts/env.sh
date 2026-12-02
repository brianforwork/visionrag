#!/usr/bin/env bash
# Source from the project root. Keep caches inside this project.
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
export XDG_CACHE_HOME="$PWD/.cache"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
