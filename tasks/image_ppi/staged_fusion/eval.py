from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from image_ppi.data import PPIPairDataset, build_pair_catalog, parse_shape
from image_ppi.eval import (
    load_threshold_config,
    parse_threshold_csv,
    plot_confusion_matrix,
    plot_xy,
    resolve_device,
    roc_pr_curves,
    setup_distributed,
)
from image_ppi.train import (
    aggregate_predictions_by_pair,
    full_binary_metrics,
    limit_pair_views_by_generated_assets,
    pick_threshold,
    threshold_scan_frame,
    validate_asset_coverage,
)
from image_ppi.staged_fusion.model import (
    FUSION_ARCH_PAIR_GATE,
    build_staged_fusion_model,
)
from image_ppi.staged_fusion.train import gather_predictions


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a staged seq+image fusion PPI model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pair_csv", default="data/image_ppi/ppi_pair_split.csv")  # reduced PPI pair split table shipped under data/image_ppi/ (relative to repo root)
    p.add_argument("--real_split_csv", default="PATH/TO/train_val_split.csv")  # protein-level real image/embedding split (user-supplied, not shipped)
    p.add_argument("--generated_metadata_csv", default=None)
    p.add_argument("--split", default="test")
    p.add_argument("--data_mode", choices=["real", "generated", "mixed"], default="real")
    p.add_argument("--generated_ratio", type=float, default=0.5)
    p.add_argument("--target_shape", default="64,144,144")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--cache_items", type=int, default=64)
    p.add_argument("--max_generated_per_protein", type=int, default=0, help="Limit generated image assets per protein; <=0 keeps all generated assets.")
    p.add_argument("--max_real_per_protein", type=int, default=16)
    p.add_argument("--strict_generated_coverage", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--threshold_policy", choices=["fixed", "youden", "balanced_accuracy"], default="youden")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--threshold_csv", default=None)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--distributed_eval", action="store_true")
    p.add_argument("--use_pair_views", action="store_true", help="Use every row in pair_csv instead of collapsed unique pairs during evaluation.")
    p.add_argument("--aggregate_eval_by_pair", action="store_true", help="Average probabilities by unique gene pair before metrics/threshold scan.")
    return p.parse_args()


def cleanup_distributed(enabled: bool) -> None:
    if enabled and dist.is_initialized():
        dist.destroy_process_group()


def checkpoint_fusion_arch(ckpt: dict) -> str:
    run_config = ckpt.get("run_config", {}) if isinstance(ckpt.get("run_config", {}), dict) else {}
    run_args = run_config.get("args", {}) if isinstance(run_config.get("args", {}), dict) else {}
    return str(ckpt.get("fusion_arch") or run_config.get("fusion_arch") or run_args.get("fusion_arch") or FUSION_ARCH_PAIR_GATE)


def load_model(checkpoint: str, device: torch.device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model_kwargs = ckpt.get("model_kwargs")
    if not model_kwargs:
        raise ValueError(f"checkpoint lacks model_kwargs: {checkpoint}")
    fusion_arch = checkpoint_fusion_arch(ckpt)
    model = build_staged_fusion_model(fusion_arch, model_kwargs).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ckpt["fusion_arch"] = fusion_arch
    return model, ckpt


def run() -> None:
    args = parse_args()
    distributed, rank, local_rank, world_size = setup_distributed(args.distributed_eval)
    main_process = rank == 0
    if distributed and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    device = resolve_device(args.device)
    target_shape = parse_shape(args.target_shape)
    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent / f"eval_{args.split}_{args.data_mode}_staged"
    if main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    full_pair_frame = build_pair_catalog(args.pair_csv, split=args.split, collapse_views=not args.use_pair_views)
    asset_probe = PPIPairDataset(
        full_pair_frame.head(0),
        real_split_csv=args.real_split_csv,
        generated_metadata_csv=args.generated_metadata_csv,
        modality="multimodal",
        data_mode=args.data_mode,
        generated_ratio=args.generated_ratio,
        target_shape=target_shape,
        cache_items=0,
        max_generated_per_protein=args.max_generated_per_protein,
        max_real_per_protein=args.max_real_per_protein,
    )
    if args.use_pair_views and args.data_mode in {"generated", "mixed"}:
        full_pair_frame = limit_pair_views_by_generated_assets(full_pair_frame, asset_probe.asset_index, args.data_mode, "multimodal")
    pair_frame = full_pair_frame
    if distributed:
        pair_frame = pair_frame.iloc[[i for i in range(len(pair_frame)) if i % world_size == rank]].reset_index(drop=True)
    dataset = PPIPairDataset(
        pair_frame,
        real_split_csv=args.real_split_csv,
        generated_metadata_csv=args.generated_metadata_csv,
        modality="multimodal",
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
        modality="multimodal",
        data_mode=args.data_mode,
        strict_generated_coverage=args.strict_generated_coverage,
    )
    if main_process:
        (out_dir / "asset_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")
        for message in coverage_warnings:
            print(f"[asset coverage warning] {message}", flush=True)
    if len(dataset) == 0:
        raise RuntimeError(f"No evaluation rows found for split={args.split!r} on rank={rank}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
    )
    model, ckpt = load_model(args.checkpoint, device)
    if distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        model = DistributedDataParallel(model, **ddp_kwargs)
    eval_model = model.module if isinstance(model, DistributedDataParallel) else model

    pred_result = gather_predictions(
        eval_model,
        loader,
        device,
        use_amp=args.amp and device.type == "cuda",
        distributed=distributed,
        world_size=world_size,
        main_process=main_process,
        disable_tqdm=not main_process,
    )

    if main_process:
        if pred_result is None:
            raise RuntimeError("main process did not receive predictions")
        labels, probs, pred_df, rank_rows = pred_result
        row_count = int(len(labels))
        if args.aggregate_eval_by_pair:
            pred_df.to_csv(out_dir / "predictions_views.csv", index=False)
            labels, probs, pred_df = aggregate_predictions_by_pair(labels, probs, pred_df)
        threshold_df = threshold_scan_frame(labels, probs)
        threshold = load_threshold_config(args.checkpoint)
        threshold_source = "threshold_config" if threshold is not None else ""
        if threshold is None:
            threshold = parse_threshold_csv(args.threshold_csv)
            threshold_source = "threshold_csv" if threshold is not None else ""
        if threshold is None:
            threshold = pick_threshold(threshold_df, args.threshold_policy, args.threshold)
            threshold_source = "current_split_scan"

        metrics = full_binary_metrics(labels.astype(int), probs, threshold=threshold)
        pred_df["pred"] = (pred_df["prob"] >= threshold).astype(int)
        pred_df.to_csv(out_dir / "predictions.csv", index=False)
        threshold_df.to_csv(out_dir / "threshold_scan.csv", index=False)
        plot_confusion_matrix(labels.astype(int), pred_df["pred"].to_numpy(dtype=int), out_dir / "confusion_matrix.pdf")
        roc_df, pr_df = roc_pr_curves(labels, probs)
        plot_xy(roc_df, "fpr", "tpr", "ROC Curve", f"AUROC = {metrics.get('auroc', float('nan')):.4f}", out_dir / "roc_curve.pdf")
        plot_xy(pr_df, "recall", "precision", "PR Curve", f"AUPRC = {metrics.get('auprc', float('nan')):.4f}", out_dir / "pr_curve.pdf")

        output = {
            "run_info": {
                "checkpoint": args.checkpoint,
                "checkpoint_stage": ckpt.get("stage"),
                "checkpoint_epoch": ckpt.get("epoch"),
                "model": ckpt.get("model_name"),
                "fusion_arch": ckpt.get("fusion_arch"),
                "pair_csv": args.pair_csv,
                "split": args.split,
                "data_mode": args.data_mode,
                "threshold_policy": args.threshold_policy,
                "threshold": float(threshold),
                "threshold_source": threshold_source,
                "threshold_csv": args.threshold_csv,
                "device": str(device),
                "rows": int(len(labels)),
                "raw_view_rows": row_count,
                "use_pair_views": bool(args.use_pair_views),
                "aggregate_eval_by_pair": bool(args.aggregate_eval_by_pair),
                "distributed_eval": bool(distributed),
                "world_size": int(world_size),
                "rank_rows": rank_rows,
                "asset_coverage": coverage,
                "model_kwargs": ckpt.get("model_kwargs", {}),
            },
            "metrics": metrics,
            "threshold_scan_top": threshold_df.sort_values(["youden", "threshold"], ascending=[False, True]).head(10).to_dict("records"),
        }
        (out_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(json.dumps(output, indent=2), flush=True)

    cleanup_distributed(distributed)


def main() -> None:
    run()


if __name__ == "__main__":
    main()

