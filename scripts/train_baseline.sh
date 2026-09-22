#!/usr/bin/env bash
#
# Train the baseline DeepGPS-3D conditional diffusion model.
#
# Configuration (batch size, learning rate, epochs, paths) is read from
# src/config.py. Override data/output locations with environment variables:
#   DEEPGPS3D_DATA_ROOT, DEEPGPS3D_MODELS_PATH, DEEPGPS3D_RESULTS_PATH
#
# Usage:
#   bash scripts/train_baseline.sh [NUM_GPUS]
#
# A protein-level split CSV must exist first:
#   python -m src.utils.make_split_csv
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

NUM_GPUS="${1:-4}"

export PYTHONUNBUFFERED=1
export NCCL_ASYNC_ERROR_HANDLING=1

echo "=================================================="
echo "DeepGPS-3D baseline training on ${NUM_GPUS} GPU(s)"
echo "=================================================="

# Build the train/val split CSV if it is missing.
python -m src.utils.make_split_csv || true

# Launch distributed training.
torchrun --nproc_per_node="${NUM_GPUS}" src/train.py
