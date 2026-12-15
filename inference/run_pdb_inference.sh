#!/usr/bin/env bash
set -euo pipefail
# Activate access-source first. The script inherits the scheduler's GPU assignment.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
exec python -u "${SCRIPT_DIR}/predict_pdb.py" "$@"
