#!/usr/bin/env python3
"""
Standalone demo inference for the baseline DeepGPS-3D model.

Given a single nucleus volume (.npy) and a precomputed ESM2 protein-sequence
embedding (.npz), this script generates the predicted 3D protein-distribution
volume with the pretrained baseline diffusion model and saves both the raw
volume (.npz) and projection PNGs. Unlike ``src/utils/run_eval.py`` it needs no
distributed setup and no split CSV, so it runs on a single GPU (or CPU).

Example
-------
    python -m src.demo_infer \
        --checkpoint weights/best_model.pth \
        --nuclei example/WASL/WASL_nuclei.npy \
        --embedding example/WASL/WASL_esm_650M_embedding.npz \
        --output outputs/WASL_pred \
        --guidance-scale 3.0 --device cuda

If a reference volume with a ground-truth channel is supplied via
``--reference`` (an .npz holding ``gt``), a GT-vs-Prediction projection grid is
also written.
"""
import argparse
import os
import sys

# Ensure the project root (parent of 'src') is importable when run as a file.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.append(_PROJECT_ROOT)

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import MODEL_CONFIG, TARGET_SIZE
from src.model.diffusion import get_diffusion_model


# ---------------------------------------------------------------------------
# Checkpoint loading (mirrors the 3-branch logic of run_eval.load_model)
# ---------------------------------------------------------------------------
def _safe_torch_load(path: str, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older torch without weights_only argument
        return torch.load(path, map_location=map_location)


def load_model(checkpoint: str, device: torch.device) -> torch.nn.Module:
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            "Download the baseline weights first, e.g.:\n"
            "  python scripts/download_weights.py --output weights/best_model.pth"
        )
    print(f"Loading checkpoint: {checkpoint}")
    ckpt = _safe_torch_load(checkpoint, map_location=device)

    if isinstance(ckpt, dict) and "models" in ckpt and "diffusion" in ckpt["models"]:
        model_obj = ckpt["models"]["diffusion"]
        if isinstance(model_obj, torch.nn.Module):
            diffusion = model_obj.to(device)
        else:
            diffusion = get_diffusion_model(MODEL_CONFIG).to(device)
            diffusion.load_state_dict(model_obj)
    elif isinstance(ckpt, torch.nn.Module):
        diffusion = ckpt.to(device)
    elif isinstance(ckpt, dict):
        # Assume a raw state_dict
        diffusion = get_diffusion_model(MODEL_CONFIG).to(device)
        diffusion.load_state_dict(ckpt)
    else:
        raise ValueError(f"Unrecognized checkpoint format: {type(ckpt)}")

    diffusion.eval()
    if hasattr(diffusion, "device"):
        setattr(diffusion, "device", device)
    return diffusion


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def _minmax(vol: np.ndarray) -> np.ndarray:
    lo, hi = float(vol.min()), float(vol.max())
    if hi > lo:
        return (vol - lo) / (hi - lo)
    return vol


def load_nuclei(path: str) -> np.ndarray:
    vol = np.load(path).astype(np.float32)
    if vol.shape != TARGET_SIZE:
        from scipy.ndimage import zoom
        factors = [t / s for t, s in zip(TARGET_SIZE, vol.shape)]
        vol = zoom(vol, factors, order=1)
    return _minmax(vol)


def load_embedding(path: str) -> np.ndarray:
    npz = np.load(path)
    key = "embedding" if "embedding" in npz else list(npz.keys())[0]
    return npz[key].astype(np.float32)


def save_projection_grid(top_vol, bottom_vol, save_png, top_label, bottom_label):
    """Save a 2x3 grid of max-intensity projections (XY/XZ/YZ)."""
    os.makedirs(os.path.dirname(os.path.abspath(save_png)), exist_ok=True)
    rows = [(top_vol, top_label), (bottom_vol, bottom_label)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for r, (vol, label) in enumerate(rows):
        projs = [np.max(vol, axis=a) for a in (0, 1, 2)]
        flat = np.concatenate([p.flatten() for p in projs])
        vmax = float(np.percentile(flat, 99.5))
        if vmax < 1e-6:
            vmax = 1.0
        for c, (proj, view) in enumerate(zip(projs, ("XY", "XZ", "YZ"))):
            axes[r, c].imshow(proj, cmap="viridis", vmin=0.0, vmax=vmax)
            axes[r, c].set_title(f"{label} {view}")
            axes[r, c].axis("off")
    plt.tight_layout()
    plt.savefig(save_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_center_slice(vol, save_png):
    os.makedirs(os.path.dirname(os.path.abspath(save_png)), exist_ok=True)
    z = vol.shape[0] // 2
    plt.imsave(save_png, vol[z], cmap="viridis")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Standalone DeepGPS-3D baseline demo inference.")
    p.add_argument("--checkpoint", required=True, help="Path to the baseline checkpoint (best_model.pth).")
    p.add_argument("--nuclei", required=True, help="Nucleus volume .npy of shape (64,144,144).")
    p.add_argument("--embedding", required=True, help="ESM2 embedding .npz with key 'embedding' (1280-d).")
    p.add_argument("--output", default="outputs/demo_pred", help="Output prefix (directory + basename).")
    p.add_argument("--reference", default=None, help="Optional .npz with a 'gt' volume for a GT-vs-Pred grid.")
    p.add_argument("--guidance-scale", type=float, default=3.0, help="Classifier-free guidance scale.")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    model = load_model(args.checkpoint, device)

    nuclei = load_nuclei(args.nuclei)          # (D,H,W) in [0,1]
    seq_emb = load_embedding(args.embedding)   # (1280,)

    nuclei_t = torch.from_numpy(nuclei).unsqueeze(0).unsqueeze(0).to(device)  # [1,1,D,H,W]
    seq_emb_t = torch.from_numpy(seq_emb).unsqueeze(0).to(device)             # [1,1280]

    print(f"Running reverse diffusion ({model.noise_steps} steps) on device={device} ...")
    with torch.no_grad():
        pred = model.sample_given_nuclei(nuclei_t, seq_emb_t, guidance_scale=args.guidance_scale)
    pred_vol = _minmax(pred[0, 0].cpu().numpy().astype(np.float32))

    out_dir = os.path.dirname(os.path.abspath(args.output))
    os.makedirs(out_dir, exist_ok=True)

    npz_path = f"{args.output}.npz"
    np.savez_compressed(npz_path, pred=pred_vol, nuclei=nuclei.astype(np.float32))
    print(f"Saved prediction volume: {npz_path}")

    save_center_slice(pred_vol, f"{args.output}_pred_center.png")

    if args.reference and os.path.isfile(args.reference):
        ref = np.load(args.reference)
        if "gt" in ref:
            gt_vol = _minmax(ref["gt"].astype(np.float32))
            save_projection_grid(gt_vol, pred_vol, f"{args.output}_gt_vs_pred.png",
                                 top_label="GT", bottom_label="Pred")
            print(f"Saved GT-vs-Pred grid: {args.output}_gt_vs_pred.png")
        else:
            save_projection_grid(nuclei, pred_vol, f"{args.output}_nuc_vs_pred.png",
                                 top_label="Nucleus", bottom_label="Pred")
    else:
        save_projection_grid(nuclei, pred_vol, f"{args.output}_nuc_vs_pred.png",
                             top_label="Nucleus", bottom_label="Pred")
        print(f"Saved Nucleus-vs-Pred grid: {args.output}_nuc_vs_pred.png")

    print("Done.")


if __name__ == "__main__":
    main()
