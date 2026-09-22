#!/usr/bin/env bash
#
# Create and configure the `deepgps3d` conda environment.
#
# Usage:
#   bash scripts/setup_env.sh
#
# Afterwards:
#   conda activate deepgps3d
set -euo pipefail

ENV_NAME="deepgps3d"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "=================================================="
echo "Setting up the ${ENV_NAME} conda environment"
echo "=================================================="

if ! command -v conda >/dev/null 2>&1; then
  echo "ERROR: conda not found on PATH. Install Miniconda/Anaconda first." >&2
  exit 1
fi

# Prefer the reproducible environment.yml; fall back to pip requirements.
if conda env list | grep -qE "^${ENV_NAME}\s"; then
  echo "Environment ${ENV_NAME} already exists; skipping creation."
else
  echo "Creating environment from environment.yml ..."
  conda env create -f "${REPO_ROOT}/environment.yml"
fi

echo ""
echo "Done. Activate with:"
echo "  conda activate ${ENV_NAME}"
echo ""
echo "If you prefer pip only:"
echo "  conda create -n ${ENV_NAME} python=3.10 -y && conda activate ${ENV_NAME}"
echo "  pip install -r ${REPO_ROOT}/requirements.txt"
