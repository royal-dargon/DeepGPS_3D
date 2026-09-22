"""
Cellpose model path configuration.
This module must be imported before importing cellpose.
"""
import os

# Point the Cellpose model path to the "cellpose_models" directory at the repo root.
# This file lives in process_data/, so one level up is the repo root.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
model_path = os.path.join(_REPO_ROOT, "cellpose_models")
os.environ['CELLPOSE_LOCAL_MODELS_PATH'] = model_path

print(f">>> Cellpose model path: {model_path}")
