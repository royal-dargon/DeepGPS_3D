#!/usr/bin/env bash
#
# Image preprocessing: segment nuclei with Cellpose and crop paired
# nucleus/protein volumes to 64 x 144 x 144 voxels.
#
# Usage:
#   bash scripts/preprocess_images.sh [START_IDX] [END_IDX] [GPU_ID]
#
# Defaults process the first 100 proteins on GPU 0. Raw stacks are expected
# under data/raw_data and outputs are written to data/process_data.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

START_IDX="${1:-0}"
END_IDX="${2:-99}"
GPU_ID="${3:-0}"

echo "Preprocessing proteins [${START_IDX}, ${END_IDX}] on GPU ${GPU_ID}"
python process_data/batch_process.py \
  --start_idx "${START_IDX}" \
  --end_idx "${END_IDX}" \
  --gpu_id "${GPU_ID}"
