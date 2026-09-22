from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

from image_ppi.metrics import average_precision, auroc
from image_ppi.data import PPIPairDataset, build_pair_catalog, parse_shape
from image_ppi.eval import plot_confusion_matrix, plot_xy, roc_pr_curves
from image_ppi.train import (
    aggregate_predictions_by_pair,
    cleanup_ddp,
    full_binary_metrics,
    gather_object_list,
    limit_pair_views_by_generated_assets,
    make_loader,
    pick_threshold,
    reduce_train_loss,
    seed_everything,
    setup_ddp,
    shard_frame,
    subset_frame,
    threshold_scan_frame,
    validate_asset_coverage,
)
from image_ppi.staged_fusion.model import (
    FUSION_ARCH_PAIR_GATE,
    FUSION_ARCH_PROTEIN_CROSS_ATTENTION,
    build_staged_fusion_model,
    checkpoint_model_kwargs,
    count_parameters,
    model_name_for_arch,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train staged seq+image fusion PPI model.")
    p.add_argument("--pair_csv", default="data/image_ppi/ppi_pair_split.csv")  # reduced PPI pair split table shipped under data/image_ppi/ (relative to repo root)
    p.add_argument("--real_split_csv", default="PATH/TO/train_val_split.csv")  # protein-level real image/embedding split (user-supplied, not shipped)
    p.add_argument("--generated_metadata_csv", default=None)
    p.add_argument("--image_checkpoint", required=True)
    p.add_argument("--sequence_checkpoint", required=True)
    p.add_argument("--out", default="outputs/image_ppi/mm_staged")
    p.add_argument("--train_mode", choices=["real", "generated", "mixed"], default="real")
    p.add_argument("--fusion_arch", choices=[FUSION_ARCH_PAIR_GATE, FUSION_ARCH_PROTEIN_CROSS_ATTENTION], default=FUSION_ARCH_PAIR_GATE)
    p.add_argument("--protein_fusion_dim", type=int, default=128)
    p.add_argument("--protein_fusion_heads", type=int, default=4)
    p.add_argument("--protein_fusion_layers", type=int, default=1)
    p.add_argument("--generated_ratio", type=float, default=0.5)
    p.add_argument("--threshold_policy", choices=["fixed", "youden", "balanced_accuracy"], default="youden")
    p.add_argument("--target_shape", default="64,144,144")
    p.add_argument("--epochs_stage1", type=int, default=8)
    p.add_argument("--epochs_stage2", type=int, default=20)
    p.add_argument("--patience_stage1", type=int, default=4)
    p.add_argument("--patience_stage2", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=16)
    p.add_argument("--lr_stage1", type=float, default=3e-4)
    p.add_argument("--lr_fusion", type=float, default=1e-4)
    p.add_argument("--lr_projector", type=float, default=1e-5)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--modality_dropout", type=float, default=0.15)
    p.add_argument("--aux_loss_weight", type=float, default=0.2)
    p.add_argument("--score_metric", choices=["val_auroc", "val_auprc", "val_loss"], default="val_auroc")
    p.add_argument("--cache_items", type=int, default=64)
    p.add_argument("--max_generated_per_protein", type=int, default=0, help="Limit generated image assets per protein; <=0 keeps all generated assets.")
    p.add_argument("--max_real_per_protein", type=int, default=16)
    p.add_argument("--strict_generated_coverage", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--smoke_rows", type=int, default=0)
    p.add_argument("--use_pair_views", action="store_true", help="Use every row in pair_csv instead of collapsing each protein pair to one row.")
    p.add_argument("--aggregate_eval_by_pair", action="store_true", help="When pair views are expanded, average probabilities by unique gene pair before metrics/threshold scan.")
    return p.parse_args()


def unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def model_inputs(batch: dict, device: torch.device) -> dict:
    return {
        "a_volume": batch["a_volume"].to(device, non_blocking=True),
        "b_volume": batch["b_volume"].to(device, non_blocking=True),
        "a_seq": batch["a_seq"].to(device, non_blocking=True),
        "b_seq": batch["b_seq"].to(device, non_blocking=True),
    }


def compute_loss(outputs: dict, labels: torch.Tensor, aux_weight: float) -> tuple[torch.Tensor, dict[str, float]]:
    main = F.binary_cross_entropy_with_logits(outputs["logit"], labels)
    image_aux = F.binary_cross_entropy_with_logits(outputs["logit_img"], labels)
    sequence_aux = F.binary_cross_entropy_with_logits(outputs["logit_seq"], labels)
    loss = main + float(aux_weight) * (image_aux + sequence_aux)
    return loss, {
        "loss": float(loss.detach().cpu().item()),
        "main_loss": float(main.detach().cpu().item()),
        "image_aux_loss": float(image_aux.detach().cpu().item()),
        "sequence_aux_loss": float(sequence_aux.detach().cpu().item()),
    }


def set_stage_train_mode(model, stage: str) -> None:
    base = unwrap_model(model)
    custom_stage_mode = getattr(base, "set_stage_train_mode", None)
    if callable(custom_stage_mode):
        custom_stage_mode(stage)
        return
    base.train()
    if stage == "stage1":
        base.image_tower.eval()
        base.sequence_tower.eval()
        base.image_classifier.eval()
        base.sequence_classifier.eval()
        base.gate.train()
        base.residual.train()
        base.fused_norm.train()
        base.final_head.train()
    elif stage == "stage2":
        base.image_tower.encoder.eval()
        base.sequence_tower.encoder.eval()
        base.image_tower.project.train()
        base.sequence_tower.project.train()
        base.image_classifier.eval()
        base.sequence_classifier.eval()
        base.gate.train()
        base.residual.train()
        base.fused_norm.train()
        base.final_head.train()
    else:
        base.train()


@torch.no_grad()
def evaluate_loss(
    model,
    loader,
    device: torch.device,
    aux_weight: float,
    use_amp: bool = False,
    distributed: bool = False,
    disable_tqdm: bool = False,
) -> float:
    model.eval()
    loss_sum = 0.0
    n_items = 0
    for batch in tqdm(loader, desc="eval loss", ncols=100, leave=False, disable=disable_tqdm):
        labels = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(**model_inputs(batch, device), return_aux=True)
            loss, _ = compute_loss(outputs, labels, aux_weight)
        loss_sum += float(loss.item()) * int(labels.numel())
        n_items += int(labels.numel())
    stats = torch.tensor([loss_sum, float(n_items)], dtype=torch.float64, device=device)
    if distributed:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    return float(stats[0].item() / max(stats[1].item(), 1.0))


@torch.no_grad()
def predict(model, loader, device: torch.device, use_amp: bool = False, disable_tqdm: bool = False):
    model.eval()
    labels: list[float] = []
    probs: list[float] = []
    rows: list[dict] = []
    for batch in tqdm(loader, desc="predict", ncols=100, leave=False, disable=disable_tqdm):
        y = batch["label"].to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(**model_inputs(batch, device), return_aux=True)
        p = torch.sigmoid(outputs["logit"])
        p_img = torch.sigmoid(outputs["logit_img"])
        p_seq = torch.sigmoid(outputs["logit_seq"])
        gate = outputs["gate"]
        gate_mean = gate.mean(dim=1)
        gate_std = gate.std(dim=1, unbiased=False)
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
                    "prob_img": float(p_img[i].cpu().item()),
                    "prob_seq": float(p_seq[i].cpu().item()),
                    "gate_mean": float(gate_mean[i].cpu().item()),
                    "gate_std": float(gate_std[i].cpu().item()),
                }
            )
    return np.asarray(labels, dtype=np.float32), np.asarray(probs, dtype=np.float32), pd.DataFrame(rows)


def gather_predictions(model, loader, device, use_amp: bool, distributed: bool, world_size: int, main_process: bool, disable_tqdm: bool):
    labels, probs, pred_df = predict(model, loader, device, use_amp=use_amp, disable_tqdm=disable_tqdm)
    payload = {
        "labels": labels.tolist(),
        "probs": probs.tolist(),
        "pred_df": pred_df.to_dict("records"),
        "rows": int(len(labels)),
    }
    gathered = gather_object_list(payload, distributed, world_size)
    if not main_process:
        return None
    merged_labels = np.asarray([x for obj in gathered for x in obj["labels"]], dtype=np.float32)
    merged_probs = np.asarray([x for obj in gathered for x in obj["probs"]], dtype=np.float32)
    merged_pred_df = pd.DataFrame([row for obj in gathered for row in obj["pred_df"]])
    if not merged_pred_df.empty and "pair_id" in merged_pred_df.columns:
        merged_pred_df = merged_pred_df.sort_values(["pair_id", "gene_a", "gene_b"]).reset_index(drop=True)
    return merged_labels, merged_probs, merged_pred_df, [int(obj["rows"]) for obj in gathered]


def metric_value(labels: np.ndarray, probs: np.ndarray, val_loss: float, metric: str) -> float:
    if metric == "val_loss":
        return -float(val_loss)
    if len(np.unique(labels.astype(int))) != 2:
        return -float(val_loss)
    if metric == "val_auprc":
        return float(average_precision(labels, probs))
    return float(auroc(labels, probs))


def save_checkpoint(
    path: Path,
    model,
    run_config: dict,
    model_kwargs: dict,
    load_report: list[dict],
    stage: str,
    epoch: int,
    score: float,
    fusion_arch: str,
) -> None:
    base = unwrap_model(model)
    torch.save(
        {
            "model": base.state_dict(),
            "model_kwargs": model_kwargs,
            "run_config": run_config,
            "load_report": load_report,
            "stage": stage,
            "epoch": int(epoch),
            "best_score": float(score),
            "model_name": base.__class__.__name__,
            "fusion_arch": fusion_arch,
        },
        path,
    )


def write_test_plots(out_dir: Path, labels: np.ndarray, probs: np.ndarray, preds: np.ndarray, metrics: dict) -> None:
    plot_confusion_matrix(labels.astype(int), preds.astype(int), out_dir / "confusion_matrix.pdf")
    roc_df, pr_df = roc_pr_curves(labels, probs)
    plot_xy(roc_df, "fpr", "tpr", "ROC Curve", f"AUROC = {metrics.get('auroc', float('nan')):.4f}", out_dir / "roc_curve.pdf")
    plot_xy(pr_df, "recall", "precision", "PR Curve", f"AUPRC = {metrics.get('auprc', float('nan')):.4f}", out_dir / "pr_curve.pdf")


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
        modality="multimodal",
        data_mode=args.train_mode,
        generated_ratio=args.generated_ratio,
        target_shape=target_shape,
        cache_items=args.cache_items,
        seed=args.seed,
        max_generated_per_protein=args.max_generated_per_protein,
        max_real_per_protein=args.max_real_per_protein,
    )
    if args.use_pair_views and args.train_mode in {"generated", "mixed"}:
        global_frames = {
            split: limit_pair_views_by_generated_assets(frame, train_dataset.asset_index, args.train_mode, "multimodal")
            for split, frame in global_frames.items()
        }
        train_dataset = PPIPairDataset(
            global_frames["train"],
            real_split_csv=args.real_split_csv,
            generated_metadata_csv=args.generated_metadata_csv,
            modality="multimodal",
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
        modality="multimodal",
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
            modality="multimodal",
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

    model_kwargs = checkpoint_model_kwargs(
        args.image_checkpoint,
        args.sequence_checkpoint,
        dropout=args.dropout,
        modality_dropout=args.modality_dropout,
        fusion_arch=args.fusion_arch,
        protein_fusion_dim=args.protein_fusion_dim,
        protein_fusion_heads=args.protein_fusion_heads,
        protein_fusion_layers=args.protein_fusion_layers,
    )
    model = build_staged_fusion_model(args.fusion_arch, model_kwargs).to(device)
    load_report = model.load_unimodal_checkpoints(args.image_checkpoint, args.sequence_checkpoint)

    if distributed:
        ddp_kwargs = {"device_ids": [local_rank], "output_device": local_rank} if device.type == "cuda" else {}
        ddp_kwargs["find_unused_parameters"] = True
        model = DistributedDataParallel(model, **ddp_kwargs)

    run_config = {
        "args": vars(args),
        "target_shape": target_shape,
        "device": str(device),
        "distributed": distributed,
        "world_size": world_size,
        "model": model_name_for_arch(args.fusion_arch),
        "fusion_arch": args.fusion_arch,
        "model_kwargs": model_kwargs,
        "pretrained": {
            "image_checkpoint": args.image_checkpoint,
            "sequence_checkpoint": args.sequence_checkpoint,
            "load_report": load_report,
        },
        "rows": {k: len(v) for k, v in global_frames.items()},
        "unique_pairs": {k: int(v[["gene_a", "gene_b", "label"]].drop_duplicates().shape[0]) for k, v in global_frames.items()},
        "use_pair_views": bool(args.use_pair_views),
        "aggregate_eval_by_pair": bool(args.aggregate_eval_by_pair),
        "asset_coverage": asset_coverage,
        "training_strategy": {
            "stage1": "freeze pretrained image/sequence towers and unimodal heads; train the selected fusion modules only",
            "stage2": "freeze bottom protein encoders and unimodal heads; train pair projectors plus selected fusion modules",
            "selection_metric": args.score_metric,
        },
    }
    if main_process:
        (out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")
        (out_dir / "load_report.json").write_text(json.dumps(load_report, indent=2), encoding="utf-8")
        print(json.dumps(run_config, indent=2), flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    logs: list[dict] = []
    best = {"score": -float("inf"), "epoch": 0, "stage": ""}
    global_epoch = 0
    t0 = time.time()

    stages = [
        ("stage1", int(args.epochs_stage1), int(args.patience_stage1), float(args.lr_stage1), None),
        ("stage2", int(args.epochs_stage2), int(args.patience_stage2), float(args.lr_fusion), float(args.lr_projector)),
    ]

    for stage_name, n_epochs, patience, lr_fusion, lr_projector in stages:
        if n_epochs <= 0:
            continue
        base_model = unwrap_model(model)
        base_model.configure_stage(stage_name)
        param_groups = base_model.parameter_groups(stage_name, lr_fusion=lr_fusion, lr_projector=lr_projector)
        opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
        if main_process:
            trainable = count_parameters(base_model)
            print(f"[{stage_name}] trainable parameters: {json.dumps(trainable)}", flush=True)

        bad_epochs = 0
        for stage_epoch in range(1, n_epochs + 1):
            global_epoch += 1
            if distributed and train_sampler is not None:
                train_sampler.set_epoch(global_epoch)
            train_dataset.set_epoch(global_epoch)
            set_stage_train_mode(model, stage_name)
            loss_sum = 0.0
            n_items = 0
            iterator = tqdm(train_loader, desc=f"{stage_name} {stage_epoch}/{n_epochs}", ncols=100) if main_process else train_loader
            for batch in iterator:
                labels = batch["label"].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type="cuda", enabled=use_amp and device.type == "cuda"):
                    outputs = model(**model_inputs(batch, device), return_aux=True)
                    loss, _ = compute_loss(outputs, labels, args.aux_loss_weight)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for group in param_groups for p in group["params"]], 1.0)
                scaler.step(opt)
                scaler.update()
                loss_sum += float(loss.item()) * int(labels.numel())
                n_items += int(labels.numel())

            train_loss = reduce_train_loss(loss_sum, n_items, device, distributed)
            eval_model = unwrap_model(model)
            val_loss = evaluate_loss(
                eval_model,
                eval_loaders["val"],
                device,
                args.aux_loss_weight,
                use_amp,
                distributed,
                disable_tqdm=not main_process,
            )
            pred_result = gather_predictions(
                eval_model,
                eval_loaders["val"],
                device,
                use_amp,
                distributed,
                world_size,
                main_process,
                disable_tqdm=not main_process,
            )
            stop_flag = torch.tensor([0], dtype=torch.int64, device=device)
            if main_process:
                if pred_result is None:
                    raise RuntimeError("main process did not receive validation predictions")
                val_labels, val_probs, _, rank_rows = pred_result
                val_auroc = float(auroc(val_labels, val_probs)) if len(np.unique(val_labels.astype(int))) == 2 else float("nan")
                val_auprc = float(average_precision(val_labels, val_probs)) if len(np.unique(val_labels.astype(int))) == 2 else float("nan")
                score = metric_value(val_labels, val_probs, val_loss, args.score_metric)
                row = {
                    "stage": stage_name,
                    "stage_epoch": stage_epoch,
                    "epoch": global_epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_auroc": val_auroc,
                    "val_auprc": val_auprc,
                    "score": score,
                    "rank_rows": rank_rows,
                }
                logs.append(row)
                print(f"[epoch {global_epoch:03d} {stage_name}] {json.dumps(row)}", flush=True)
                if score > float(best["score"]):
                    best = {"score": score, "epoch": global_epoch, "stage": stage_name}
                    bad_epochs = 0
                    save_checkpoint(
                        out_dir / "best_model.pt",
                        model,
                        run_config,
                        model_kwargs,
                        load_report,
                        stage_name,
                        global_epoch,
                        score,
                        args.fusion_arch,
                    )
                else:
                    bad_epochs += 1
                    if bad_epochs >= patience:
                        print(f"[{stage_name}] early stopping at stage epoch {stage_epoch}; best={best}", flush=True)
                        stop_flag[0] = 1
            if distributed:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                break

        if distributed:
            dist.barrier()
        ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
        unwrap_model(model).load_state_dict(ckpt["model"])
        if distributed:
            dist.barrier()

    if main_process:
        (out_dir / "train_log.json").write_text(json.dumps(logs, indent=2), encoding="utf-8")

    if distributed:
        dist.barrier()
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    eval_model = unwrap_model(model)
    eval_model.load_state_dict(ckpt["model"])

    eval_cache = {}
    for split, loader in eval_loaders.items():
        split_loss = evaluate_loss(
            eval_model,
            loader,
            device,
            args.aux_loss_weight,
            use_amp,
            distributed,
            disable_tqdm=True,
        )
        pred_result = gather_predictions(
            eval_model,
            loader,
            device,
            use_amp,
            distributed,
            world_size,
            main_process,
            disable_tqdm=not main_process,
        )
        if main_process:
            if pred_result is None:
                raise RuntimeError(f"main process did not receive {split} predictions")
            labels, probs, pred_df, rank_rows = pred_result
            row_labels, row_probs, row_pred_df = labels, probs, pred_df
            if args.aggregate_eval_by_pair:
                labels, probs, pred_df = aggregate_predictions_by_pair(labels, probs, pred_df)
            scan_df = threshold_scan_frame(labels, probs)
            eval_cache[split] = {
                "labels": labels,
                "probs": probs,
                "pred_df": pred_df,
                "row_labels": row_labels,
                "row_probs": row_probs,
                "row_pred_df": row_pred_df,
                "scan_df": scan_df,
                "loss": split_loss,
                "rank_rows": rank_rows,
            }
            scan_df.to_csv(out_dir / f"threshold_scan_{split}.csv", index=False)
            if args.aggregate_eval_by_pair:
                row_pred_df.to_csv(out_dir / f"predictions_{split}_views.csv", index=False)
            print(f"[{split}] collected {len(row_labels)} rows, metrics_rows={len(labels)} across ranks {rank_rows}", flush=True)

    if main_process:
        threshold_policy = args.threshold_policy
        val_threshold = pick_threshold(eval_cache["val"]["scan_df"], threshold_policy, args.threshold)
        metrics = {}
        threshold_scan = {
            "selected_on_val": {
                "policy": threshold_policy,
                "threshold": float(val_threshold),
                "val_rows": int(len(eval_cache["val"]["labels"])),
            }
        }
        for split, cached in eval_cache.items():
            labels = cached["labels"]
            probs = cached["probs"]
            pred_df = cached["pred_df"]
            scan_df = cached["scan_df"]
            split_metrics = full_binary_metrics(labels.astype(int), probs, threshold=val_threshold)
            split_metrics["loss"] = float(cached["loss"])
            split_metrics["rank_rows"] = cached["rank_rows"]
            metrics[split] = split_metrics
            threshold_scan[split] = {
                "policy": threshold_policy,
                "threshold": float(val_threshold),
                "best_youden": scan_df.sort_values(["youden", "threshold"], ascending=[False, True]).iloc[0].to_dict(),
                "best_balanced_accuracy": scan_df.sort_values(["balanced_accuracy", "threshold"], ascending=[False, True]).iloc[0].to_dict(),
            }
            pred_df["pred"] = (pred_df["prob"] >= val_threshold).astype(int)
            pred_df.to_csv(out_dir / f"predictions_{split}.csv", index=False)
            print(f"[{split}] {json.dumps(split_metrics, indent=2)}", flush=True)

        plot_split = "test" if "test" in eval_cache else "val"
        plot_labels = eval_cache[plot_split]["labels"]
        plot_probs = eval_cache[plot_split]["probs"]
        plot_preds = (plot_probs >= val_threshold).astype(int)
        write_test_plots(out_dir, plot_labels, plot_probs, plot_preds, metrics[plot_split])

        calibration = {
            "policy": threshold_policy,
            "threshold": float(val_threshold),
            "source_split": "val",
            "threshold_policy": threshold_policy,
        }
        output = {
            "run_info": {
                "model": model_name_for_arch(args.fusion_arch),
                "fusion_arch": args.fusion_arch,
                "train_mode": args.train_mode,
                "best": best,
                "checkpoint_best": {
                    "stage": ckpt.get("stage"),
                    "epoch": ckpt.get("epoch"),
                    "best_score": ckpt.get("best_score"),
                },
                "pretrained": run_config["pretrained"],
                "model_kwargs": model_kwargs,
            },
            "metrics": metrics,
            "threshold_scan": threshold_scan,
            "calibration": calibration,
        }
        (out_dir / "threshold_config.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
        (out_dir / "metrics.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"[train] done in {(time.time() - t0) / 60:.1f} min; outputs -> {out_dir}", flush=True)

    cleanup_ddp(distributed)


def main() -> None:
    run()


if __name__ == "__main__":
    main()

