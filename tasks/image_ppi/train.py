from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from image_ppi.metrics import average_precision, auroc
from image_ppi.data import PPIPairDataset, build_pair_catalog, parse_shape
from image_ppi.model import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPI ablation models (image / sequence / multimodal).")
    p.add_argument("--pair_csv", default="data/image_ppi/ppi_pair_split.csv")  # reduced PPI pair split table shipped under data/image_ppi/ (relative to repo root)
    p.add_argument("--real_split_csv", default="PATH/TO/train_val_split.csv")  # protein-level real image/embedding split (user-supplied, not shipped)
    p.add_argument("--generated_metadata_csv", default=None, help="Generated metadata CSV, comma-separated CSVs, glob pattern, or directory containing generated_*_metadata.csv.")
    p.add_argument("--out", default="outputs/image_ppi/run_001")
    p.add_argument("--modality", choices=["image", "sequence", "multimodal"], default="image")
    p.add_argument("--train_mode", choices=["real", "generated", "mixed"], default="mixed")
    p.add_argument("--threshold_policy", choices=["fixed", "youden", "balanced_accuracy"], default="youden")
    p.add_argument("--generated_ratio", type=float, default=0.5)
    p.add_argument("--target_shape", default="64,144,144")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--image_base_channels", type=int, default=12)
    p.add_argument("--image_embedding_dim", type=int, default=128)
    p.add_argument("--sequence_input_dim", type=int, default=1280)
    p.add_argument("--sequence_hidden_dim", type=int, default=512)
    p.add_argument("--pair_hidden_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--fusion_heads", type=int, default=4)
    p.add_argument("--cache_items", type=int, default=64)
    p.add_argument("--max_generated_per_protein", type=int, default=0, help="Limit generated image assets per protein; <=0 keeps all generated assets.")
    p.add_argument("--max_real_per_protein", type=int, default=16, help="Limit real image assets indexed per protein; <=0 keeps all real assets.")
    p.add_argument(
        "--strict_generated_coverage",
        action="store_true",
        help="For mixed image/multimodal runs, fail if any pair protein lacks generated images. Generated mode is always strict.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--smoke_rows", type=int, default=0, help="Limit each split to the first N rows for quick smoke tests.")
    p.add_argument("--use_pair_views", action="store_true", help="Use every row in pair_csv instead of collapsing each protein pair to one row.")
    p.add_argument("--aggregate_eval_by_pair", action="store_true", help="When pair views are expanded, average probabilities by unique gene pair before metrics/threshold scan.")
    return p.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_ddp() -> tuple[torch.device, bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    distributed = world_size > 1
    if distributed:
        dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    if torch.cuda.is_available():
        if distributed:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device, distributed, rank, local_rank, world_size


def cleanup_ddp(distributed: bool) -> None:
    if distributed and dist.is_initialized():
        dist.destroy_process_group()


def shard_frame(frame: pd.DataFrame, rank: int, world_size: int) -> pd.DataFrame:
    if world_size <= 1:
        return frame.reset_index(drop=True)
    idx = [i for i in range(len(frame)) if i % world_size == rank]
    return frame.iloc[idx].reset_index(drop=True)


def gather_object_list(obj, distributed: bool, world_size: int):
    if not distributed or world_size <= 1:
        return [obj]
    gathered = [None for _ in range(world_size)]
    dist.all_gather_object(gathered, obj)
    return gathered


def reduce_train_loss(loss_sum: float, n_items: int, device: torch.device, distributed: bool) -> float:
    stats = torch.tensor([loss_sum, float(n_items)], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return float(stats[0].item() / max(stats[1].item(), 1.0))


def model_inputs(batch: dict, modality: str, device: torch.device):
    kwargs = {}
    if modality in {"image", "multimodal"}:
        kwargs["a_volume"] = batch["a_volume"].to(device, non_blocking=True)
        kwargs["b_volume"] = batch["b_volume"].to(device, non_blocking=True)
    if modality in {"sequence", "multimodal"}:
        kwargs["a_seq"] = batch["a_seq"].to(device, non_blocking=True)
        kwargs["b_seq"] = batch["b_seq"].to(device, non_blocking=True)
    return kwargs


@torch.no_grad()
def evaluate_loss(model, loader, device, modality: str, use_amp: bool = False, disable_tqdm: bool = False, distributed: bool = False) -> float:
    model.eval()
    loss_sum = 0.0
    n_items = 0
    for batch in tqdm(loader, desc="eval loss", ncols=100, leave=False, disable=disable_tqdm):
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(**model_inputs(batch, modality, device))
            loss = F.binary_cross_entropy_with_logits(logits, y)
        loss_sum += float(loss.item()) * int(y.numel())
        n_items += int(y.numel())
    stats = torch.tensor([loss_sum, float(n_items)], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    if float(stats[1].item()) <= 0.0:
        return float("nan")
    return float(stats[0].item() / stats[1].item())


@torch.no_grad()
def predict(model, loader, device, modality: str, use_amp: bool = False, disable_tqdm: bool = False):
    model.eval()
    labels: list[float] = []
    probs: list[float] = []
    rows: list[dict] = []
    for batch in tqdm(loader, desc="predict", ncols=100, leave=False, disable=disable_tqdm):
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            logits = model(**model_inputs(batch, modality, device))
        p = torch.sigmoid(logits)
        labels.extend(y.cpu().numpy().tolist())
        probs.extend(p.cpu().numpy().tolist())
        for i in range(len(p)):
            rows.append(
                {
                    "pair_id": int(batch["pair_id"][i]),
                    "pair_view_index": int(batch.get("pair_view_index", [0] * len(p))[i]),
                    "pair_view_count": int(batch.get("pair_view_count", [1] * len(p))[i]),
                    "gene_a": batch["gene_a"][i],
                    "gene_b": batch["gene_b"][i],
                    "split": batch["split"][i],
                    "data_mode": batch["data_mode"][i],
                    "a_image_kind": batch.get("a_image_kind", [""] * len(p))[i],
                    "b_image_kind": batch.get("b_image_kind", [""] * len(p))[i],
                    "a_image_path": batch.get("a_image_path", [""] * len(p))[i],
                    "b_image_path": batch.get("b_image_path", [""] * len(p))[i],
                    "a_seq_path": batch.get("a_seq_path", [""] * len(p))[i],
                    "b_seq_path": batch.get("b_seq_path", [""] * len(p))[i],
                    "label": float(y[i].cpu().item()),
                    "prob": float(p[i].cpu().item()),
                }
            )
    return np.asarray(labels, dtype=np.float32), np.asarray(probs, dtype=np.float32), pd.DataFrame(rows)


def confusion_counts(labels: np.ndarray, preds: np.ndarray) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    preds = np.asarray(preds, dtype=np.int64)
    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def threshold_scan_frame(labels: np.ndarray, probs: np.ndarray) -> pd.DataFrame:
    thresholds = np.unique(np.r_[0.0, 1.0, probs])
    rows = []
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    for threshold in thresholds:
        preds = (probs >= threshold).astype(np.int64)
        c = confusion_counts(labels, preds)
        tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
        total = max(int(labels.size), 1)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        specificity = tn / max(tn + fp, 1)
        f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
        rows.append(
            {
                "threshold": float(threshold),
                "accuracy": float((tp + tn) / total),
                "balanced_accuracy": float((recall + specificity) / 2.0),
                "youden": float(recall + specificity - 1.0),
                "precision": float(precision),
                "recall": float(recall),
                "specificity": float(specificity),
                "f1": float(f1),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            }
        )
    return pd.DataFrame(rows)


def pick_threshold(scan_df: pd.DataFrame, policy: str, fixed_threshold: float = 0.5) -> float:
    if policy == "fixed":
        return float(fixed_threshold)
    metric = "youden" if policy == "youden" else "balanced_accuracy"
    row = scan_df.sort_values([metric, "threshold"], ascending=[False, True]).iloc[0]
    return float(row["threshold"])


def full_binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probs, dtype=np.float64)
    preds = (probs >= threshold).astype(np.int64)
    c = confusion_counts(labels, preds)
    tn, fp, fn, tp = c["tn"], c["fp"], c["fn"], c["tp"]
    total = max(int(labels.size), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    denom = max(((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5, 1e-12)
    out = {
        "threshold": float(threshold),
        "n": int(labels.size),
        "positive": int((labels == 1).sum()),
        "negative": int((labels == 0).sum()),
        "accuracy": float((tp + tn) / total),
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "f1": float(f1),
        "balanced_accuracy": float((recall + specificity) / 2.0),
        "matthews_corrcoef": float(((tp * tn) - (fp * fn)) / denom),
        "confusion_matrix_pred_by_gt": [[tn, fn], [fp, tp]],
    }
    if len(np.unique(labels)) == 2:
        out["auroc"] = float(auroc(labels, probs))
        out["auprc"] = float(average_precision(labels, probs))
    else:
        out["auroc"] = None
        out["auprc"] = None
    return out




def limit_pair_views_by_generated_assets(pair_frame: pd.DataFrame, asset_index, data_mode: str, modality: str) -> pd.DataFrame:
    if modality not in {"image", "multimodal"} or data_mode not in {"generated", "mixed"}:
        return pair_frame.reset_index(drop=True)
    if "pair_view_index" not in pair_frame.columns:
        return pair_frame.reset_index(drop=True)
    rows = []
    group_cols = ["split", "gene_a", "gene_b", "label"]
    for _, gdf in pair_frame.groupby(group_cols, sort=False):
        first = gdf.iloc[0]
        split = str(first["split"])
        gene_a = str(first["gene_a"])
        gene_b = str(first["gene_b"])
        gen_a = len(asset_index.generated_pool(split, gene_a))
        gen_b = len(asset_index.generated_pool(split, gene_b))
        keep_n = min(len(gdf), gen_a, gen_b)
        if keep_n <= 0:
            rows.append(gdf)
        else:
            rows.append(gdf.sort_values("pair_view_index").head(keep_n))
    if not rows:
        return pair_frame.reset_index(drop=True)
    out = pd.concat(rows, ignore_index=True)
    group_cols = ["gene_a", "gene_b", "label", "split"]
    out["pair_view_index"] = out.groupby(group_cols, sort=False).cumcount().astype(np.int64)
    out["pair_view_count"] = out.groupby(group_cols, sort=False)["label"].transform("size").astype(np.int64)
    return out.reset_index(drop=True)

def aggregate_predictions_by_pair(labels: np.ndarray, probs: np.ndarray, pred_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    if pred_df.empty:
        return labels, probs, pred_df
    required = {"gene_a", "gene_b", "label", "prob"}
    missing = required - set(pred_df.columns)
    if missing:
        raise ValueError(f"Cannot aggregate predictions by pair; missing columns: {sorted(missing)}")
    work = pred_df.copy()
    work["_label_int"] = work["label"].astype(float).round().astype(int)
    group_cols = ["split", "gene_a", "gene_b", "_label_int"]
    rows = []
    for _, gdf in work.groupby(group_cols, sort=True):
        row = gdf.iloc[0].to_dict()
        row["label"] = int(row["_label_int"])
        row["prob"] = float(gdf["prob"].astype(float).mean())
        row["view_count"] = int(len(gdf))
        if "pair_id" in gdf.columns:
            row["pair_id"] = int(gdf["pair_id"].min())
        for col in ["a_image_path", "b_image_path", "a_image_kind", "b_image_kind", "data_mode"]:
            if col in gdf.columns:
                values = sorted({str(x) for x in gdf[col].dropna().tolist()})
                row[col] = ";".join(values[:8])
        row.pop("_label_int", None)
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["split", "gene_a", "gene_b", "label"]).reset_index(drop=True)
    return out["label"].to_numpy(dtype=np.float32), out["prob"].to_numpy(dtype=np.float32), out

def subset_frame(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows and max_rows > 0:
        return frame.head(max_rows).reset_index(drop=True)
    return frame.reset_index(drop=True)


def _frame_genes(frame: pd.DataFrame) -> list[str]:
    genes: set[str] = set()
    if frame.empty:
        return []
    for col in ("gene_a", "gene_b"):
        if col in frame.columns:
            genes.update(str(x) for x in frame[col].dropna().tolist())
    return sorted(genes)


def summarize_asset_coverage(asset_index, split_frames: dict[str, pd.DataFrame]) -> dict:
    summary: dict[str, dict] = {}
    for split, frame in split_frames.items():
        genes = _frame_genes(frame)
        real_counts = {gene: len(asset_index.real_pool(split, gene)) for gene in genes}
        generated_counts = {gene: len(asset_index.generated_pool(split, gene)) for gene in genes}
        real_missing = [gene for gene, count in real_counts.items() if count <= 0]
        generated_missing = [gene for gene, count in generated_counts.items() if count <= 0]
        summary[split] = {
            "pairs": int(len(frame)),
            "proteins": int(len(genes)),
            "real": {
                "total_assets": int(sum(real_counts.values())),
                "proteins_with_assets": int(sum(count > 0 for count in real_counts.values())),
                "missing_proteins": int(len(real_missing)),
                "missing_examples": real_missing[:20],
                "min_assets_per_protein": int(min(real_counts.values())) if real_counts else 0,
                "max_assets_per_protein": int(max(real_counts.values())) if real_counts else 0,
            },
            "generated": {
                "total_assets": int(sum(generated_counts.values())),
                "proteins_with_assets": int(sum(count > 0 for count in generated_counts.values())),
                "missing_proteins": int(len(generated_missing)),
                "missing_examples": generated_missing[:20],
                "min_assets_per_protein": int(min(generated_counts.values())) if generated_counts else 0,
                "max_assets_per_protein": int(max(generated_counts.values())) if generated_counts else 0,
            },
        }
    return summary


def coverage_messages(
    coverage: dict,
    modality: str,
    data_mode: str,
    strict_generated_coverage: bool = False,
) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    for split, item in coverage.items():
        real_missing = int(item["real"]["missing_proteins"])
        generated_missing = int(item["generated"]["missing_proteins"])
        if real_missing:
            errors.append(
                f"{split}: {real_missing}/{item['proteins']} proteins lack real image/embedding assets; "
                f"examples={item['real']['missing_examples']}"
            )
        if modality == "sequence":
            continue
        if data_mode == "generated" and generated_missing:
            errors.append(
                f"{split}: {generated_missing}/{item['proteins']} proteins lack generated image assets; "
                f"examples={item['generated']['missing_examples']}"
            )
        elif data_mode == "mixed" and generated_missing:
            message = (
                f"{split}: {generated_missing}/{item['proteins']} proteins lack generated image assets; "
                f"mixed mode will use real fallback for these proteins; examples={item['generated']['missing_examples']}"
            )
            if strict_generated_coverage:
                errors.append(message)
            else:
                warnings.append(message)
    return errors, warnings


def validate_asset_coverage(
    asset_index,
    split_frames: dict[str, pd.DataFrame],
    modality: str,
    data_mode: str,
    strict_generated_coverage: bool = False,
) -> tuple[dict, list[str]]:
    coverage = summarize_asset_coverage(asset_index, split_frames)
    errors, warnings = coverage_messages(
        coverage,
        modality=modality,
        data_mode=data_mode,
        strict_generated_coverage=strict_generated_coverage,
    )
    if errors:
        hint = (
            "Pass all required generated metadata files, for example "
            "--generated_metadata_csv PATH/TO/generated_images "  # generated images are user-produced, not shipped
            "after creating generated_train_metadata.csv, generated_val_metadata.csv, and generated_test_metadata.csv."
        )
        raise RuntimeError("Asset coverage check failed before training/evaluation:\n- " + "\n- ".join(errors) + "\n" + hint)
    return coverage, warnings


def make_loader(dataset, batch_size: int, shuffle: bool, num_workers: int, distributed: bool = False):
    sampler = DistributedSampler(dataset, shuffle=shuffle) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return loader, sampler


def run() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device, distributed, rank, local_rank, world_size = setup_ddp()
    main_process = rank == 0
    use_amp = bool(args.amp and device.type == "cuda")
    target_shape = parse_shape(args.target_shape)

    out_dir = Path(args.out)
    if main_process:
        out_dir.mkdir(parents=True, exist_ok=True)

    pair_frame = build_pair_catalog(args.pair_csv, split=None, collapse_views=not args.use_pair_views)
    global_frames = {
        split: subset_frame(pair_frame[pair_frame["split"].astype(str).eq(split)].reset_index(drop=True), args.smoke_rows)
        for split in ["train", "val", "test"]
    }
    train_dataset = PPIPairDataset(
        global_frames["train"],
        real_split_csv=args.real_split_csv,
        generated_metadata_csv=args.generated_metadata_csv,
        modality=args.modality,
        data_mode=args.train_mode,
        generated_ratio=args.generated_ratio,
        target_shape=target_shape,
        cache_items=args.cache_items,
        seed=args.seed,
        max_generated_per_protein=args.max_generated_per_protein,
        max_real_per_protein=args.max_real_per_protein,
    )
    if args.use_pair_views and args.train_mode in {"generated", "mixed"} and args.modality in {"image", "multimodal"}:
        global_frames = {
            split: limit_pair_views_by_generated_assets(frame, train_dataset.asset_index, args.train_mode, args.modality)
            for split, frame in global_frames.items()
        }
        train_dataset = PPIPairDataset(
            global_frames["train"],
            real_split_csv=args.real_split_csv,
            generated_metadata_csv=args.generated_metadata_csv,
            modality=args.modality,
            data_mode=args.train_mode,
            generated_ratio=args.generated_ratio,
            target_shape=target_shape,
            cache_items=args.cache_items,
            seed=args.seed,
            max_generated_per_protein=args.max_generated_per_protein,
            max_real_per_protein=args.max_real_per_protein,
            asset_index=train_dataset.asset_index,
        )
    if len(train_dataset) == 0:
        raise RuntimeError("No training rows were found.")

    asset_coverage, coverage_warnings = validate_asset_coverage(
        train_dataset.asset_index,
        global_frames,
        modality=args.modality,
        data_mode=args.train_mode,
        strict_generated_coverage=args.strict_generated_coverage,
    )
    if main_process:
        (out_dir / "asset_coverage.json").write_text(json.dumps(asset_coverage, indent=2), encoding="utf-8")
        for message in coverage_warnings:
            print(f"[asset coverage warning] {message}", flush=True)

    eval_frames = {
        split: shard_frame(frame, rank, world_size) if distributed else frame
        for split, frame in global_frames.items()
    }
    eval_datasets = {
        split: PPIPairDataset(
            frame,
            real_split_csv=args.real_split_csv,
            generated_metadata_csv=args.generated_metadata_csv,
            modality=args.modality,
            data_mode=args.train_mode,
            generated_ratio=args.generated_ratio,
            target_shape=target_shape,
            cache_items=args.cache_items,
            seed=args.seed,
            max_generated_per_protein=args.max_generated_per_protein,
            max_real_per_protein=args.max_real_per_protein,
            asset_index=train_dataset.asset_index,
        )
        for split, frame in eval_frames.items()
    }
    for ds in eval_datasets.values():
        ds.set_epoch(0)

    train_loader, train_sampler = make_loader(train_dataset, args.batch_size, True, args.num_workers, distributed)
    eval_loaders = {
        split: make_loader(dataset, args.batch_size, False, args.num_workers, False)[0]
        for split, dataset in eval_datasets.items()
    }

    model = build_model(
        modality=args.modality,
        image_base_channels=args.image_base_channels,
        image_embedding_dim=args.image_embedding_dim,
        sequence_input_dim=args.sequence_input_dim,
        sequence_hidden_dim=args.sequence_hidden_dim,
        pair_hidden_dim=args.pair_hidden_dim,
        dropout=args.dropout,
        fusion_heads=args.fusion_heads,
    ).to(device)
    if distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        if args.modality != "multimodal":
            ddp_kwargs["find_unused_parameters"] = True
        model = DistributedDataParallel(model, **ddp_kwargs)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_config = {
        "args": vars(args),
        "target_shape": target_shape,
        "device": str(device),
        "distributed": distributed,
        "world_size": world_size,
        "model": "PPIPredictor",
        "modality": args.modality,
        "train_mode": args.train_mode,
        "rows": {k: len(v) for k, v in global_frames.items()},
        "unique_pairs": {k: int(v[["gene_a", "gene_b", "label"]].drop_duplicates().shape[0]) for k, v in global_frames.items()},
        "use_pair_views": bool(args.use_pair_views),
        "aggregate_eval_by_pair": bool(args.aggregate_eval_by_pair),
        "asset_coverage": asset_coverage,
    }
    if main_process:
        (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
        print(json.dumps(run_config, indent=2))

    logs = []
    best_score = -float("inf")
    best_epoch = 0
    bad_epochs = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        if distributed and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        train_dataset.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        n_items = 0
        iterator = tqdm(train_loader, desc=f"train {epoch}/{args.epochs}", ncols=100) if main_process else train_loader
        for batch in iterator:
            y = batch["label"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(**model_inputs(batch, args.modality, device))
                loss = F.binary_cross_entropy_with_logits(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            loss_sum += float(loss.item()) * int(y.numel())
            n_items += int(y.numel())

        train_loss = reduce_train_loss(loss_sum, n_items, device, distributed)
        eval_model = model.module if isinstance(model, DistributedDataParallel) else model
        if sum(len(ds) for ds in eval_datasets.values()) > 0 and len(global_frames["val"]) > 0:
            val_loss = evaluate_loss(
                eval_model,
                eval_loaders["val"],
                device,
                args.modality,
                use_amp,
                disable_tqdm=not main_process,
                distributed=distributed,
            )
        else:
            val_loss = train_loss
        stop_flag = torch.tensor([0], dtype=torch.int64, device=device)
        if main_process:
            logs.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
            print(f"[epoch {epoch:03d}] train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
            score = -val_loss
            if score > best_score:
                best_score = score
                best_epoch = epoch
                bad_epochs = 0
                torch.save(
                    {
                        "model": eval_model.state_dict(),
                        "run_config": run_config,
                        "target_shape": target_shape,
                        "model_kwargs": {
                            "modality": args.modality,
                            "image_base_channels": args.image_base_channels,
                            "image_embedding_dim": args.image_embedding_dim,
                            "sequence_input_dim": args.sequence_input_dim,
                            "sequence_hidden_dim": args.sequence_hidden_dim,
                            "pair_hidden_dim": args.pair_hidden_dim,
                            "dropout": args.dropout,
                            "fusion_heads": args.fusion_heads,
                        },
                    },
                    out_dir / "best_model.pt",
                )
            else:
                bad_epochs += 1
                if bad_epochs >= args.patience:
                    print(f"[train] early stopping at epoch {epoch}; best epoch {best_epoch}")
                    stop_flag[0] = 1
        if distributed:
            dist.broadcast(stop_flag, src=0)
        if int(stop_flag.item()) == 1:
            break

    if distributed:
        dist.barrier()

    if main_process:
        (out_dir / "train_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")

    if distributed:
        dist.barrier()

    eval_model = model.module if isinstance(model, DistributedDataParallel) else model
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    eval_model.load_state_dict(ckpt["model"])

    eval_cache = {}
    for split, loader in eval_loaders.items():
        split_loss = evaluate_loss(
            eval_model,
            loader,
            device,
            args.modality,
            use_amp,
            disable_tqdm=True,
            distributed=distributed,
        )
        labels, probs, pred_df = predict(eval_model, loader, device, args.modality, use_amp, disable_tqdm=not main_process)
        payload = {
            "labels": labels.tolist(),
            "probs": probs.tolist(),
            "pred_df": pred_df.to_dict("records"),
            "rows": int(len(labels)),
        }
        gathered = gather_object_list(payload, distributed, world_size)
        if main_process:
            merged_labels = np.asarray([x for obj in gathered for x in obj["labels"]], dtype=np.float32)
            merged_probs = np.asarray([x for obj in gathered for x in obj["probs"]], dtype=np.float32)
            merged_pred_df = pd.DataFrame([row for obj in gathered for row in obj["pred_df"]])
            if not merged_pred_df.empty and "pair_id" in merged_pred_df.columns:
                merged_pred_df = merged_pred_df.sort_values(["pair_id", "gene_a", "gene_b"]).reset_index(drop=True)
            row_labels, row_probs, row_pred_df = merged_labels, merged_probs, merged_pred_df
            if args.aggregate_eval_by_pair:
                merged_labels, merged_probs, merged_pred_df = aggregate_predictions_by_pair(merged_labels, merged_probs, merged_pred_df)
            scan_df = threshold_scan_frame(merged_labels, merged_probs)
            eval_cache[split] = {
                "labels": merged_labels,
                "probs": merged_probs,
                "pred_df": merged_pred_df,
                "row_labels": row_labels,
                "row_probs": row_probs,
                "row_pred_df": row_pred_df,
                "scan_df": scan_df,
                "loss": split_loss,
            }
            scan_df.to_csv(out_dir / f"threshold_scan_{split}.csv", index=False)
            if args.aggregate_eval_by_pair:
                row_pred_df.to_csv(out_dir / f"predictions_{split}_views.csv", index=False)
            print(f"[{split}] collected {len(row_labels)} rows, metrics_rows={len(merged_labels)} across {len(gathered)} ranks")
        else:
            eval_cache[split] = None

    if main_process:
        threshold_policy = args.threshold_policy
        if "val" in eval_cache and eval_cache["val"] is not None:
            val_threshold = pick_threshold(eval_cache["val"]["scan_df"], threshold_policy, args.threshold)
        elif eval_cache:
            first_split = next(k for k, v in eval_cache.items() if v is not None)
            val_threshold = pick_threshold(eval_cache[first_split]["scan_df"], threshold_policy, args.threshold)
        else:
            val_threshold = float(args.threshold)

        metrics = {}
        threshold_scan = {
            "selected_on_val": {
                "policy": threshold_policy,
                "threshold": val_threshold,
                "val_rows": int(len(eval_cache.get("val", {}).get("labels", []))) if eval_cache.get("val") is not None else 0,
            }
        }
        for split, cached in eval_cache.items():
            if cached is None:
                continue
            labels = cached["labels"]
            probs = cached["probs"]
            pred_df = cached["pred_df"]
            scan_df = cached["scan_df"]
            split_metrics = full_binary_metrics(labels.astype(int), probs, threshold=val_threshold)
            split_metrics["loss"] = float(cached.get("loss", float("nan")))
            metrics[split] = split_metrics
            threshold_scan[split] = {
                "policy": threshold_policy,
                "threshold": val_threshold,
                "best_youden": scan_df.sort_values(["youden", "threshold"], ascending=[False, True]).iloc[0].to_dict(),
                "best_balanced_accuracy": scan_df.sort_values(["balanced_accuracy", "threshold"], ascending=[False, True]).iloc[0].to_dict(),
            }
            pred_df["pred"] = (pred_df["prob"] >= val_threshold).astype(int)
            pred_df.to_csv(out_dir / f"predictions_{split}.csv", index=False)
            print(f"[{split}] {json.dumps(split_metrics, indent=2)}")

        calibration = {
            "policy": threshold_policy,
            "threshold": float(val_threshold),
            "source_split": "val",
            "threshold_policy": threshold_policy,
        }
        (out_dir / "threshold_config.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        (out_dir / "metrics.json").write_text(json.dumps({"metrics": metrics, "threshold_scan": threshold_scan, "calibration": calibration}, indent=2), encoding="utf-8")
        print(f"[train] done in {(time.time() - t0) / 60:.1f} min; outputs -> {out_dir}")

    cleanup_ddp(distributed)


def main() -> None:
    run()


if __name__ == "__main__":
    main()
