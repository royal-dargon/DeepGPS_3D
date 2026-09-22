#!/usr/bin/env bash
#
# Protein-sequence preprocessing: encode each protein with ESM2-650M and save a
# 1280-dimensional embedding (<protein>_esm_650M_embedding.npz) next to its
# processed image data.
#
# Usage:
#   bash scripts/preprocess_sequences.sh [GPU_ID] [ESM_MODEL]
#
# ESM_MODEL defaults to the Hugging Face id facebook/esm2_t33_650M_UR50D and may
# be a local path. Set HF_ENDPOINT to use a mirror if needed.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

GPU_ID="${1:-0}"
ESM_MODEL="${2:-facebook/esm2_t33_650M_UR50D}"
DATA_DIR="${DEEPGPS3D_DATA_ROOT:-${REPO_ROOT}/data/process_data}"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Encoding protein sequences with ESM2 (${ESM_MODEL}) on GPU ${GPU_ID}"
python src/data/preprocess_protein_sequences.py \
  --data-path "${DATA_DIR}" \
  --output-dir "${DATA_DIR}" \
  --esm-model "${ESM_MODEL}" \
  --device cuda
