from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from image_ppi.data import PPIPairDataset, build_pair_catalog, parse_shape
from image_ppi.train import aggregate_predictions_by_pair, confusion_counts, full_binary_metrics, limit_pair_views_by_generated_assets, pick_threshold, predict, threshold_scan_frame, validate_asset_coverage
from image_ppi.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained PPI ablation model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pair_csv", default="data/image_ppi/ppi_pair_split.csv")  # reduced PPI pair split table shipped under data/image_ppi/ (relative to repo root)
    p.add_argument("--real_split_csv", default="PATH/TO/train_val_split.csv")  # protein-level real image/embedding split (user-supplied, not shipped)
    p.add_argument("--generated_metadata_csv", default=None, help="Generated metadata CSV, comma-separated CSVs, glob pattern, or directory containing generated_*_metadata.csv.")
    p.add_argument("--split", default="test")
    p.add_argument("--modality", choices=["image", "sequence", "multimodal"], default="image")
    p.add_argument("--data_mode", choices=["real", "generated", "mixed"], default="real")
    p.add_argument("--generated_ratio", type=float, default=0.5)
    p.add_argument("--target_shape", default="64,144,144")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--cache_items", type=int, default=64)
    p.add_argument("--max_generated_per_protein", type=int, default=0, help="Limit generated image assets per protein; <=0 keeps all generated assets.")
    p.add_argument("--max_real_per_protein", type=int, default=16, help="Limit real image assets indexed per protein; <=0 keeps all real assets.")
    p.add_argument(
        "--strict_generated_coverage",
        action="store_true",
        help="For mixed image/multimodal eval, fail if any pair protein lacks generated images. Generated mode is always strict.",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--threshold_policy", choices=["fixed", "youden", "balanced_accuracy"], default="youden")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--threshold_csv", default=None, help="Optional validation threshold scan CSV to reuse a fixed threshold.")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--distributed_eval", action="store_true", help="Enable distributed evaluation when launched with torchrun. Defaults to auto-detect via env vars.")
    p.add_argument("--use_pair_views", action="store_true", help="Use every row in pair_csv instead of collapsed unique pairs during evaluation.")
    p.add_argument("--aggregate_eval_by_pair", action="store_true", help="Average probabilities by unique gene pair before metrics/threshold scan.")
    return p.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is false")
    return torch.device(device_arg)


def setup_distributed(enabled: bool) -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_dist = bool(enabled or world_size > 1)
    if use_dist:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
    return use_dist, rank, local_rank, world_size


def cleanup_distributed(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def gather_object_list(obj, enabled: bool, world_size: int):
    if not enabled or world_size <= 1:
        return [obj]
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, obj)
    return gathered


def reduce_sum_dict(data: dict[str, float], enabled: bool, device: torch.device) -> dict[str, float]:
    if not enabled:
        return data
    keys = list(data.keys())
    tensor = torch.tensor([float(data[k]) for k in keys], dtype=torch.float64, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return {k: float(tensor[i].item()) for i, k in enumerate(keys)}


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 18,
            "font.weight": "bold",
            "axes.labelsize": 22,
            "axes.labelweight": "bold",
            "axes.titlesize": 24,
            "axes.titleweight": "bold",
            "xtick.labelsize": 18,
            "ytick.labelsize": 18,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_confusion_matrix(labels: np.ndarray, preds: np.ndarray, out_pdf: Path) -> None:
    c = confusion_counts(labels, preds)
    counts = np.array([[c["tn"], c["fn"]], [c["fp"], c["tp"]]], dtype=np.int64)
    col_totals = counts.sum(axis=0, keepdims=True)
    props = counts / np.maximum(col_totals, 1)
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    im = ax.imshow(props, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_box_aspect(1)
    ax.set_xticks([0, 1], labels=["GT 0", "GT 1"], fontweight="bold")
    ax.set_yticks([0, 1], labels=["Pred 0", "Pred 1"], fontweight="bold")
    ax.set_xlabel("GT", fontweight="bold")
    ax.set_ylabel("Pred", fontweight="bold")
    ax.set_title("Confusion Matrix", fontweight="bold")
    for i in range(2):
        for j in range(2):
            color = "white" if props[i, j] >= 0.55 else "black"
            ax.text(j, i, f"{counts[i, j]}\n{props[i, j]:.1%}", ha="center", va="center", color=color, fontweight="bold", fontsize=24)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Proportion within GT", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def plot_xy(df: pd.DataFrame, x: str, y: str, title: str, auc_text: str, out_pdf: Path) -> None:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.plot(df[x], df[y], color="#1f77b4", linewidth=4)
    if x == "fpr":
        ax.plot([0, 1], [0, 1], color="#808080", linewidth=2, linestyle="--")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_box_aspect(1)
    ax.set_xlabel(x.upper().replace("FPR", "False Positive Rate"), fontweight="bold")
    ax.set_ylabel(y.upper().replace("TPR", "True Positive Rate"), fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.text(0.55, 0.08, auc_text, transform=ax.transAxes, fontweight="bold", fontsize=20)
    ax.grid(True, linewidth=1.2, alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(fig)


def load_model(checkpoint: str, modality: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model_kwargs = ckpt.get("model_kwargs", {})
    model = build_model(modality=modality, **{k: v for k, v in model_kwargs.items() if k != "modality"}).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def parse_threshold_csv(path: str | None) -> float | None:
    if not path:
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    if "threshold" not in df.columns:
        raise ValueError(f"threshold_csv missing threshold column: {path}")
    if "youden" in df.columns:
        row = df.sort_values(["youden", "threshold"], ascending=[False, True]).iloc[0]
    elif "balanced_accuracy" in df.columns:
        row = df.sort_values(["balanced_accuracy", "threshold"], ascending=[False, True]).iloc[0]
    else:
        row = df.iloc[0]
    return float(row["threshold"])


def load_threshold_config(checkpoint: str) -> float | None:
    path = Path(checkpoint).parent / "threshold_config.json"
    if not path.exists():
        return None
    obj = json.loads(path.read_text(encoding="utf-8"))
    if "threshold" not in obj:
        return None
    return float(obj["threshold"])


def roc_pr_curves(labels: np.ndarray, probs: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    if len(np.unique(labels)) != 2:
        return pd.DataFrame({"fpr": [0.0, 1.0], "tpr": [0.0, 1.0]}), pd.DataFrame({"recall": [0.0, 1.0], "precision": [1.0, 0.0]})
    order = np.argsort(-probs)
    y = labels[order]
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    n_pos = max(int((labels == 1).sum()), 1)
    n_neg = max(int((labels == 0).sum()), 1)
    roc_df = pd.DataFrame({"fpr": np.r_[0.0, fp / n_neg], "tpr": np.r_[0.0, tp / n_pos]})
    pr_df = pd.DataFrame({"recall": np.r_[0.0, tp / n_pos], "precision": np.r_[1.0, tp / np.maximum(tp + fp, 1)]})
    return roc_df, pr_df


def run() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed(args.distributed_eval)
    main_process = rank == 0
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = resolve_device(args.device)
    target_shape = parse_shape(args.target_shape)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent / f"eval_{args.split}_{args.data_mode}_{args.modality}"
    if main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    full_pair_frame = build_pair_catalog(args.pair_csv, split=args.split, collapse_views=not args.use_pair_views)
    asset_probe = PPIPairDataset(
        full_pair_frame.head(0),
        real_split_csv=args.real_split_csv,
        generated_metadata_csv=args.generated_metadata_csv,
        modality=args.modality,
        data_mode=args.data_mode,
        generated_ratio=args.generated_ratio,
        target_shape=target_shape,
        cache_items=0,
        max_generated_per_protein=args.max_generated_per_protein,
        max_real_per_protein=args.max_real_per_protein,
    )
    if args.use_pair_views and args.data_mode in {"generated", "mixed"}:
        full_pair_frame = limit_pair_views_by_generated_assets(full_pair_frame, asset_probe.asset_index, args.data_mode, args.modality)
    pair_frame = full_pair_frame
    if distributed:
        pair_frame = pair_frame.iloc[[i for i in range(len(pair_frame)) if i % world_size == rank]].reset_index(drop=True)
    dataset = PPIPairDataset(
        pair_frame,
        real_split_csv=args.real_split_csv,
        generated_metadata_csv=args.generated_metadata_csv,
        modality=args.modality,
        data_mode=args.data_mode,
        generated_ratio=args.generated_ratio,
        target_shape=target_shape,
        cache_items=args.cache_items,
        max_generated_per_protein=args.max_generated_per_protein,
        max_real_per_protein=args.max_real_per_protein,
        asset_index=asset_probe.asset_index,
    )
    coverage, coverage_warnings = validate_asset_coverage(
        dataset.asset_index,
        {args.split: full_pair_frame},
        modality=args.modality,
        data_mode=args.data_mode,
        strict_generated_coverage=args.strict_generated_coverage,
    )
    if main_process:
        (out_dir / "asset_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
        for message in coverage_warnings:
            print(f"[asset coverage warning] {message}", flush=True)
    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation rows found for split={args.split!r} on rank={rank}")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=args.num_workers > 0)
    model, _ = load_model(args.checkpoint, args.modality, device)
    if distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DistributedDataParallel(model, **ddp_kwargs)
    eval_model = model.module if isinstance(model, DistributedDataParallel) else model

    labels, probs, pred_df = predict(eval_model, loader, device, args.modality, use_amp=args.amp and device.type == "cuda", disable_tqdm=not main_process)
    payload = {
        "labels": labels.tolist(),
        "probs": probs.tolist(),
        "pred_df": pred_df.to_dict("records"),
        "rows": int(len(dataset)),
    }
    gathered = gather_object_list(payload, distributed, world_size)

    if main_process:
        merged_labels = np.asarray([x for obj in gathered for x in obj["labels"]], dtype=np.float32)
        merged_probs = np.asarray([x for obj in gathered for x in obj["probs"]], dtype=np.float32)
        merged_pred_df = pd.DataFrame([row for obj in gathered for row in obj["pred_df"]])
        row_count = int(len(merged_labels))
        if args.aggregate_eval_by_pair:
            merged_pred_df.to_csv(out_dir / "predictions_views.csv", index=False)
            merged_labels, merged_probs, merged_pred_df = aggregate_predictions_by_pair(merged_labels, merged_probs, merged_pred_df)
        threshold_df = threshold_scan_frame(merged_labels, merged_probs)
        threshold = load_threshold_config(args.checkpoint)
        threshold_source = "threshold_config" if threshold is not None else ""
        if threshold is None:
            threshold = parse_threshold_csv(args.threshold_csv)
            threshold_source = "threshold_csv" if threshold is not None else ""
        if threshold is None:
            threshold = pick_threshold(threshold_df, args.threshold_policy, args.threshold)
            threshold_source = "current_split_scan"
        metrics = full_binary_metrics(merged_labels.astype(int), merged_probs, threshold=threshold)
        merged_pred_df["pred"] = (merged_pred_df["prob"] >= threshold).astype(int)
        merged_pred_df.to_csv(out_dir / "predictions.csv", index=False)
        threshold_df.to_csv(out_dir / "threshold_scan.csv", index=False)
        plot_confusion_matrix(merged_labels.astype(int), merged_pred_df["pred"].to_numpy(dtype=int), out_dir / "confusion_matrix.pdf")

        roc_df, pr_df = roc_pr_curves(merged_labels, merged_probs)
        plot_xy(roc_df, "fpr", "tpr", "ROC Curve", f"AUROC = {metrics.get('auroc', float('nan')):.4f}", out_dir / "roc_curve.pdf")
        plot_xy(pr_df, "recall", "precision", "PR Curve", f"AUPRC = {metrics.get('auprc', float('nan')):.4f}", out_dir / "pr_curve.pdf")

        output = {
            "run_info": {
                "checkpoint": args.checkpoint,
                "pair_csv": args.pair_csv,
                "split": args.split,
                "modality": args.modality,
                "data_mode": args.data_mode,
                "threshold_policy": args.threshold_policy,
                "threshold": threshold,
                "threshold_source": threshold_source,
                "threshold_csv": args.threshold_csv,
                "device": str(device),
                "rows": int(len(merged_labels)),
                "raw_view_rows": row_count,
                "use_pair_views": bool(args.use_pair_views),
                "aggregate_eval_by_pair": bool(args.aggregate_eval_by_pair),
                "distributed_eval": bool(distributed),
                "world_size": int(world_size),
                "rank_rows": [int(obj["rows"]) for obj in gathered],
                "asset_coverage": coverage,
            },
            "metrics": metrics,
            "threshold_scan_top": threshold_df.sort_values(["youden", "threshold"], ascending=[False, True]).head(10).to_dict("records"),
        }
        (out_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output, indent=2))

    cleanup_distributed(distributed)


if __name__ == "__main__":
    run()
