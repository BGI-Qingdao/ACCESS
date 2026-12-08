#!/usr/bin/env bash
set -euo pipefail
# Activate ACCESS_ESMC_HF before launching; inherit scheduler's CUDA_VISIBLE_DEVICES.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
exec python -u "${SCRIPT_DIR}/bulk_inference.py" "$@"
