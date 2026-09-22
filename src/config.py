"""
Configuration file defining all parameters for the DeepGPS-3D project.

Paths are resolved relative to the repository root by default and can be
overridden through environment variables so the project is portable across
machines:

- DEEPGPS3D_DATA_ROOT      -> processed per-protein data directory
- DEEPGPS3D_MODELS_PATH    -> directory holding checkpoints/ (training output)
- DEEPGPS3D_RESULTS_PATH   -> directory holding evaluation outputs / split CSV
- DEEPGPS3D_CHECKPOINT     -> path to the baseline checkpoint used for inference
"""

import os

# ---------------------------------------------------------------------------
# Base paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_PATH = os.path.join(PROJECT_ROOT, "raw_data")

# Processed per-protein data directory (nuc/pro/mask npy + ESM embeddings).
PROCESSED_DATA_PATH = os.environ.get(
    "DEEPGPS3D_DATA_ROOT",
    os.path.join(PROJECT_ROOT, "data", "process_data"),
)
# Training output directory: checkpoints/ live under this path.
MODELS_PATH = os.environ.get(
    "DEEPGPS3D_MODELS_PATH",
    os.path.join(PROJECT_ROOT, "output", "saved_models"),
)
# Evaluation output directory: also expected to hold train_val_split.csv.
RESULTS_PATH = os.environ.get(
    "DEEPGPS3D_RESULTS_PATH",
    os.path.join(PROJECT_ROOT, "output", "results"),
)

# ---------------------------------------------------------------------------
# Sequence data
# ---------------------------------------------------------------------------
PROTEIN_SEQUENCE_FILE = os.path.join(DATA_ROOT, "opencell_protein_sequence.tsv")
PROTEIN_NAMES_FILE = os.path.join(PROJECT_ROOT, "all_name.txt")

# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------
TARGET_SIZE = (64, 144, 144)  # depth (Z), height (H), width (W)
CELLPOSE_DIAMETER_NUC = 100
CELLPOSE_DIAMETER_PRO = 100

# ---------------------------------------------------------------------------
# ESM model configuration
# ---------------------------------------------------------------------------
# Choose the ESM2 model size: "large" (default) or "medium".
ESM_MODEL_SIZE = "large"

# Configurations for the different ESM2 model sizes.
ESM_MODEL_CONFIGS = {
    "xxlarge": {
        "name": "facebook/esm2_t48_15B_UR50D",  # 48 layers, 15B params
        "embed_dim": 5120,
        "layers": 48,
        "params": "15B"
    },
    "xlarge": {
        "name": "facebook/esm2_t36_3B_UR50D",  # 36 layers, 3B params
        "embed_dim": 2560,
        "layers": 36,
        "params": "3B"
    },
    "large": {
        "name": "facebook/esm2_t33_650M_UR50D",  # 33 layers, 650M params
        "embed_dim": 1280,
        "layers": 33,
        "params": "650M"
    },
    "medium": {
        "name": "facebook/esm2_t30_150M_UR50D",  # 30 layers, 150M params
        "embed_dim": 640,
        "layers": 30,
        "params": "150M"
    }
}

# The selected ESM model configuration.
SELECTED_ESM_CONFIG = ESM_MODEL_CONFIGS[ESM_MODEL_SIZE]

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_CONFIG = {
    # Diffusion parameters
    "diffusion": {
        "noise_steps": 1000,           # number of denoising steps
        "beta_start": 1e-4,            # beta schedule start
        "beta_end": 0.02,             # beta schedule end
        "img_size": TARGET_SIZE,       # volume size
    },

    # Conditional UNet parameters
    "unet": {
        "in_channels": 2,              # noisy protein volume + nucleus condition
        "out_channels": 1,             # predicted protein volume
        "time_dim": 256,               # time-embedding dimension
        "sequence_dim": SELECTED_ESM_CONFIG["embed_dim"],  # aligned with ESM embedding dim
        "seq_len": 2000,               # max sequence length
        "channels": [32, 64, 128, 256],  # channels per level
        "attention_levels": [False, False, False, True],  # attention only at the bottleneck
        "n_res_blocks": 2,             # residual blocks per level
        "n_heads": 8,                  # number of attention heads
        "sequence_encoder": "precomputed",  # use precomputed features (no ESM at train time)
    },

    # Sequence encoder parameters
    "sequence_encoder": {
        "embed_dim": 512,              # final projected embedding dim (matches unet.sequence_dim)
        "hidden_dim": 1024,            # hidden dim (for transformer/cnn encoder)
        "num_layers": 6,               # number of layers (transformer encoder)
        "num_heads": 8,                # number of attention heads (transformer encoder)
        "dropout": 0.1,                # dropout rate

        # ESM parameters
        "esm_model": SELECTED_ESM_CONFIG["name"],  # selected ESM model
        "esm_embed_dim": SELECTED_ESM_CONFIG["embed_dim"],  # ESM raw embedding dim
        "use_flash_attn": False,        # whether to use Flash Attention
    }
}

# ---------------------------------------------------------------------------
# Training configuration
# ---------------------------------------------------------------------------
TRAIN_CONFIG = {
    "batch_size": 6,                   # batch size (with grad accumulation for a larger effective batch)
    "lr": 1e-4,                        # learning rate
    "epochs": 50,                      # number of epochs
    "save_interval": 3,                # checkpoint save interval
    "eval_interval": 3,                # evaluation interval
    "device": "cuda",                  # device
    "num_workers": 4,                  # dataloader workers
    "resume": False,                   # resume from checkpoint
    "checkpoint": None,                # checkpoint path
    "train_ratio": 0.8,                # train fraction
    "val_ratio": 0.1,                  # validation fraction
    "test_ratio": 0.1,                 # test fraction
    "seed": 42,                        # random seed
    "grad_accum_steps": 2,             # gradient accumulation steps (effective batch = 12)

    # Reuse the model configuration
    **MODEL_CONFIG,
}

# ---------------------------------------------------------------------------
# Prediction / evaluation configuration
# ---------------------------------------------------------------------------
PREDICT_CONFIG = {
    "batch_size": 8,                   # batch size
    "eval_batch_size": 4,              # eval batch size (used by the eval script)
    "device": "cuda",                  # device
    "num_samples": 5,                  # samples generated per input
    # Baseline checkpoint used for inference. Override with DEEPGPS3D_CHECKPOINT
    # or by passing an explicit path on the command line.
    "checkpoint": os.environ.get("DEEPGPS3D_CHECKPOINT", "best_model.pth"),

    # Sequence encoder options (inherited from MODEL_CONFIG)
    "sequence_encoder": MODEL_CONFIG["unet"]["sequence_encoder"],
    "esm_model": MODEL_CONFIG["sequence_encoder"]["esm_model"],
    "use_flash_attn": False,
}
