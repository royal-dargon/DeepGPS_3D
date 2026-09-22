"""
Training script v3: contrastive learning for protein mislocalization.

Key changes vs train_twin.py (v2):
  1. ESMTwinMislocModelV3.forward() returns (logits, pair_repr, h_wt, h_mut)
     so the training loop can access individual sequence embeddings without
     running the ESM encoder a second time.

  2. forward_twin_v3(): SupCon is now applied to *individual* sequence
     embeddings (h_wt, h_mut) with per-sequence PRIMARY_LOCATION labels
     (8 classes), NOT to the pair representation. This directly trains the
     encoder to produce location-discriminative embeddings — which is the
     stated contrastive learning goal.

     v2 applied SupCon to pair_repr (concat4) with binary pair labels.
     That trained the *pair space* but did not directly optimise individual
     sequence embedding quality.

  3. MislocPairDatasetV3 / PairPadCollatorV3 read wt_primary_location and
     mut_primary_location columns and encode them as integer tensors.

  4. Default pair_repr="diff_only": the classification head sees
     e_mut - e_wt, which semantically captures "how much did the mutation
     shift the sequence embedding?". Semantically cleaner than concat4 for
     predicting whether the location changed.

  5. Individual embeddings (h_wt, h_mut separately) are exported alongside
     pair_repr so downstream kNN/prototype evaluation can be run on both.

Usage:
    # single GPU
    python train_misloc_embedding.py \\
        --config configs/misloc_embedding.yaml --gpus 0

    # multi GPU
    python train_misloc_embedding.py \\
        --config configs/misloc_embedding.yaml --gpus 0,1,2,3
"""

import csv
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
import argparse
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix,
)

# Shared modules (models.py, losses.py, dataset.py) live in this same directory.
_ROOT = Path(__file__).parent
sys.path.insert(0, str(_ROOT))

from models  import ESMTwinMislocModel, load_tokenizer
from losses  import SupConLoss, compute_pair_weights
from dataset import MislocPairDataset, PairPadCollator, LOCATION_MAP

logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
    level=logging.INFO,
)
log = logging.getLogger(__name__)

# Normalise "Vesicles" → "vesicles"
_LOC_MAP = {k.lower(): v for k, v in LOCATION_MAP.items()}
_LOC_MAP.update(LOCATION_MAP)   # keep originals too


def _encode_loc(loc_str):
    """Return integer location label, or -1 for unknown locations."""
    v = LOCATION_MAP.get(loc_str, _LOC_MAP.get(loc_str.lower(), -1))
    return v


# ---------------------------------------------------------------------------
# V3 model: forward() returns individual embeddings too
# ---------------------------------------------------------------------------

class ESMTwinMislocModelV3(ESMTwinMislocModel):
    """
    Thin subclass that exposes h_wt and h_mut from forward() so the training
    loop can compute SupCon on individual embeddings without a second encoder
    pass. Works correctly with nn.DataParallel (DataParallel concatenates all
    tensor outputs along dim=0 from each device shard).

    Returns: (logits [B,2], pair_repr [B,D], h_wt [B,H], h_mut [B,H])
    """

    def forward(self, wt_input_ids, wt_attention_mask,
                mut_input_ids, mut_attention_mask):
        h_wt, h_mut, pair = self.encode_pair(
            wt_input_ids, wt_attention_mask,
            mut_input_ids, mut_attention_mask,
        )
        logits = self.head(pair)
        return logits, pair, h_wt, h_mut


# ---------------------------------------------------------------------------
# V3 dataset: reads wt_primary_location and mut_primary_location
# ---------------------------------------------------------------------------

class MislocPairDatasetV3(MislocPairDataset):
    """
    Extends MislocPairDataset to read wt_primary_location and
    mut_primary_location from the v3 pair CSV (produced by
    build_misloc_pair_dataset_v3.py). Falls back gracefully if
    those columns are missing (e.g. when running on v1/v2 data).
    """

    def __init__(self, csv_path):
        self.samples = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                # mut_primary_location is authoritative for the mutant;
                # fall back to old 'primary_location' column for v1/v2 data.
                mut_loc = row.get(
                    "mut_primary_location",
                    row.get("primary_location", ""),
                )
                wt_loc = row.get("wt_primary_location", "")

                self.samples.append({
                    "wt_sequence":          row["wt_sequence"],
                    "mut_sequence":         row["mut_sequence"],
                    "label":                int(row["label"]),
                    "gene":                 row["gene"],
                    "mutation":             row["mutation"],
                    "variant":              row["variant"],
                    "primary_location":     mut_loc,       # backward compat
                    "wt_primary_location":  wt_loc,
                    "mut_primary_location": mut_loc,
                })


class PairPadCollatorV3(PairPadCollator):
    """
    Extends PairPadCollator to add wt_loc_label and mut_loc_label integer
    tensors for use in the SupCon loss. Unknown locations are encoded as -1
    and masked out in forward_twin_v3().
    """

    def __call__(self, features):
        batch = super().__call__(features)
        batch["wt_loc_label"] = torch.tensor(
            [_encode_loc(f["wt_primary_location"])  for f in features],
            dtype=torch.long,
        )
        batch["mut_loc_label"] = torch.tensor(
            [_encode_loc(f["mut_primary_location"]) for f in features],
            dtype=torch.long,
        )
        return batch


def build_pair_loaders_v3(data_dir, tokenizer, batch_size=16, max_length=1022,
                          num_workers=4, oversample_train=False):
    """Build train/val/test DataLoaders using V3 dataset and collator."""
    data_dir = Path(data_dir)
    collator = PairPadCollatorV3(tokenizer, max_length=max_length)
    loaders  = {}

    for split, fname in [("train", "train_pairs.csv"),
                         ("valid", "valid_pairs.csv"),
                         ("test",  "test_pairs.csv")]:
        ds = MislocPairDatasetV3(data_dir / fname)

        if split == "train" and oversample_train:
            labels      = [s["label"] for s in ds.samples]
            class_count = [labels.count(c) for c in (0, 1)]
            sample_w    = [1.0 / class_count[lbl] for lbl in labels]
            sampler = WeightedRandomSampler(
                weights     = sample_w,
                num_samples = len(sample_w),
                replacement = True,
            )
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, collate_fn=collator,
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=(split == "train"),
                num_workers=num_workers, pin_memory=True, collate_fn=collator,
            )

    return loaders["train"], loaders["valid"], loaders["test"]


# ---------------------------------------------------------------------------
# Forward helper (v3)
# ---------------------------------------------------------------------------

def forward_twin_v3(model, batch, loss_fn, device, lambda_supcon=0.0,
                    supcon_loss_fn=None):
    """
    Forward pass for v3 training.

    SupCon is applied to *individual* sequence embeddings (h_wt, h_mut)
    with per-sequence primary_location integer labels — NOT to pair_repr.
    Samples with unknown location (label=-1) are masked out of SupCon.
    """
    wt_ids  = batch["wt_input_ids"].to(device)
    wt_msk  = batch["wt_attention_mask"].to(device)
    mut_ids = batch["mut_input_ids"].to(device)
    mut_msk = batch["mut_attention_mask"].to(device)
    labels  = batch["label"].to(device)

    # logits, pair_repr, h_wt, h_mut all come from the same forward pass
    logits, pair_repr, h_wt, h_mut = model(wt_ids, wt_msk, mut_ids, mut_msk)

    loss_cls = loss_fn(logits, labels)
    loss     = loss_cls

    if lambda_supcon > 0.0 and supcon_loss_fn is not None:
        wt_loc  = batch["wt_loc_label"].to(device)   # [B], -1 = unknown
        mut_loc = batch["mut_loc_label"].to(device)  # [B]

        # L2-normalise individual embeddings before contrastive loss
        e_wt  = F.normalize(h_wt,  dim=-1)  # [B, H]
        e_mut = F.normalize(h_mut, dim=-1)  # [B, H]

        # Stack into a single pool: [2B, H] with [2B] location labels
        all_embs = torch.cat([e_wt,  e_mut],  dim=0)   # [2B, H]
        all_locs = torch.cat([wt_loc, mut_loc], dim=0)  # [2B]

        # Mask out samples with unknown location (-1)
        valid = all_locs >= 0
        if valid.sum() > 1:
            loss_sc = supcon_loss_fn(all_embs[valid], all_locs[valid])
            loss    = loss_cls + lambda_supcon * loss_sc

    return loss, logits, labels, pair_repr, h_wt, h_mut


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_binary_metrics(all_logits, all_labels):
    probs  = torch.softmax(torch.tensor(all_logits), dim=-1).numpy()
    scores = probs[:, 1]
    preds  = probs.argmax(axis=-1)
    labels = np.array(all_labels)

    m = {
        "accuracy":          float(accuracy_score(labels, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "precision":         float(precision_score(labels, preds, zero_division=0)),
        "recall":            float(recall_score(labels, preds, zero_division=0)),
        "f1":                float(f1_score(labels, preds, zero_division=0)),
        "f1_macro":          float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    try:
        m["auroc"] = float(roc_auc_score(labels, scores))
    except ValueError:
        m["auroc"] = None
    try:
        m["auprc"] = float(average_precision_score(labels, scores))
    except ValueError:
        m["auprc"] = None
    m["confusion_matrix"] = confusion_matrix(labels, preds, labels=[0, 1]).tolist()
    return m


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_epoch(model, loader, optimizer, scheduler, loss_fn, device,
                lambda_supcon, supcon_loss_fn, grad_clip, grad_accum,
                epoch, total_epochs):
    model.train()
    total_loss = 0.0
    all_logits = []
    all_labels = []

    pbar = tqdm(loader, desc=f"Train [{epoch}/{total_epochs}]", ncols=100, leave=False)
    optimizer.zero_grad()
    for step, batch in enumerate(pbar):
        loss, logits, labels, _, _, _ = forward_twin_v3(
            model, batch, loss_fn, device, lambda_supcon, supcon_loss_fn,
        )
        (loss / grad_accum).backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item()
        all_logits.extend(logits.detach().cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    m = compute_binary_metrics(all_logits, all_labels)
    m["loss"] = total_loss / len(loader)
    return m


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, lambda_supcon, supcon_loss_fn, split="Val"):
    model.eval()
    total_loss   = 0.0
    all_logits   = []
    all_labels   = []
    all_genes    = []
    all_mutations= []
    all_variants = []
    all_pair_repr= []
    all_h_wt     = []
    all_h_mut    = []

    pbar = tqdm(loader, desc=f"  {split}", ncols=100, leave=False)
    for batch in pbar:
        loss, logits, labels, pair_repr, h_wt, h_mut = forward_twin_v3(
            model, batch, loss_fn, device, lambda_supcon, supcon_loss_fn,
        )
        total_loss += loss.item()
        all_logits.extend(logits.detach().cpu().tolist())
        all_labels.extend(labels.cpu().tolist())
        all_genes    += batch["gene"]
        all_mutations+= batch["mutation"]
        all_variants += batch["variant"]
        all_pair_repr.append(pair_repr.detach().cpu())
        all_h_wt.append(h_wt.detach().cpu())
        all_h_mut.append(h_mut.detach().cpu())
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    m = compute_binary_metrics(all_logits, all_labels)
    m["loss"] = total_loss / len(loader)

    meta = {
        "logits":     all_logits,
        "labels":     all_labels,
        "genes":      all_genes,
        "mutations":  all_mutations,
        "variants":   all_variants,
        "embeddings": torch.cat(all_pair_repr, dim=0).numpy(),  # pair repr (backward compat)
        "h_wt":       torch.cat(all_h_wt,     dim=0).numpy(),  # individual embeddings
        "h_mut":      torch.cat(all_h_mut,     dim=0).numpy(),
    }
    return m, meta


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------

def save_predictions(meta, out_path):
    probs  = torch.softmax(torch.tensor(meta["logits"]), dim=-1).numpy()
    preds  = probs.argmax(axis=-1)
    scores = probs[:, 1]
    with open(out_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["gene", "mutation", "variant", "label", "pred",
                         "score_misloc1", "correct"])
        for i in range(len(meta["labels"])):
            writer.writerow([
                meta["genes"][i], meta["mutations"][i], meta["variants"][i],
                meta["labels"][i], int(preds[i]),
                f"{scores[i]:.6f}", int(int(preds[i]) == meta["labels"][i]),
            ])


def save_embeddings(meta, out_path):
    """Save pair_repr AND individual h_wt / h_mut embeddings."""
    np.savez_compressed(
        out_path,
        embeddings = meta["embeddings"],   # pair repr (for eval_embeddings.py compat)
        h_wt       = meta["h_wt"],         # individual wt/seq_A embeddings
        h_mut      = meta["h_mut"],        # individual mut/seq_B embeddings
        labels     = np.array(meta["labels"]),
        genes      = np.array(meta["genes"]),
        variants   = np.array(meta["variants"]),
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg, gpus=None):
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
        gpu_list = [int(g) for g in gpus.split(",")]
    else:
        gpu_list = list(range(torch.cuda.device_count()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu  = len(gpu_list) if torch.cuda.is_available() else 0
    log.info(f"Using {n_gpu} GPU(s): {gpus or 'all'} → device={device}")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    batch_size = cfg.get("batch_size", 16)
    grad_accum = cfg.get("grad_accum", 2)
    log.info(
        f"batch_size={batch_size} × grad_accum={grad_accum} "
        f"× n_gpu={max(n_gpu,1)} = effective {batch_size * grad_accum * max(n_gpu,1)}"
    )
    log.info(f"pooling={cfg.get('pooling','mean')}  pair_repr={cfg.get('pair_repr','diff_only')}")
    log.info(f"lambda_supcon={cfg.get('lambda_supcon',1.0)}  temperature={cfg.get('temperature',0.07)}")

    # Data
    tokenizer = load_tokenizer(cfg["model_path"])
    train_loader, val_loader, test_loader = build_pair_loaders_v3(
        data_dir        = cfg["data_dir"],
        tokenizer       = tokenizer,
        batch_size      = batch_size,
        max_length      = cfg.get("max_length", 1022),
        num_workers     = cfg.get("num_workers", 4),
        oversample_train= cfg.get("oversample_train", True),
    )
    log.info(
        f"oversample_train={cfg.get('oversample_train',True)} | "
        f"train={len(train_loader.dataset)} "
        f"val={len(val_loader.dataset)} "
        f"test={len(test_loader.dataset)}"
    )

    # Model
    lora_cfg = cfg.get("lora_cfg", None)   # None → use LORA_DEFAULTS (r=16)
    model = ESMTwinMislocModelV3(
        model_path   = cfg["model_path"],
        num_classes  = 2,
        pooling_mode = cfg.get("pooling", "mean"),
        pair_repr    = cfg.get("pair_repr", "diff_only"),
        dropout      = cfg.get("dropout", 0.3),
        lora_cfg     = lora_cfg,
    ).to(device)
    model.print_trainable()

    if n_gpu > 1:
        model = nn.DataParallel(model, device_ids=list(range(n_gpu)))
        log.info(f"DataParallel enabled on {n_gpu} GPUs")

    # Loss
    class_weights, pos_weight = compute_pair_weights(cfg["data_dir"])
    log.info(f"class_weights={class_weights.tolist()}  pos_weight={pos_weight.item():.4f}")

    loss_fn = (
        nn.CrossEntropyLoss(
            weight         = class_weights.to(device),
            label_smoothing= cfg.get("label_smoothing", 0.0),
        )
        if cfg.get("use_class_weight", True)
        else nn.CrossEntropyLoss(label_smoothing=cfg.get("label_smoothing", 0.0))
    )

    lambda_supcon  = cfg.get("lambda_supcon", 1.0)
    supcon_loss_fn = (
        SupConLoss(temperature=cfg.get("temperature", 0.07)).to(device)
        if lambda_supcon > 0.0 else None
    )

    # Optimizer — differential LR: LoRA params vs classification head
    base = model.module if isinstance(model, nn.DataParallel) else model
    lora_params = [p for n, p in base.named_parameters() if "lora_" in n and p.requires_grad]
    head_params = [p for n, p in base.named_parameters() if "lora_" not in n and p.requires_grad]
    optimizer = AdamW([
        {"params": lora_params, "lr": cfg.get("lr_lora", 1e-4)},
        {"params": head_params,  "lr": cfg.get("lr_head", 5e-4)},
    ], weight_decay=cfg.get("weight_decay", 0.01))

    steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
    total_steps     = steps_per_epoch * cfg.get("epochs", 20)
    scheduler = OneCycleLR(
        optimizer,
        max_lr      = [cfg.get("lr_lora", 1e-4), cfg.get("lr_head", 5e-4)],
        total_steps = total_steps,
        pct_start   = cfg.get("warmup_pct", 0.1),
    )

    # Training with early stopping
    # early_stop_metric: "auroc" (recommended, threshold-independent) | "f1_macro"
    stop_metric  = cfg.get("early_stop_metric", "auroc")
    best_stop    = -1.0
    patience     = cfg.get("patience", 5)
    no_improve   = 0
    best_ckpt    = out_dir / "best_model.pt"
    total_epochs = cfg.get("epochs", 20)
    grad_clip    = cfg.get("grad_clip", 1.0)
    log.info(f"early_stop_metric={stop_metric}")

    epoch_bar = tqdm(range(1, total_epochs + 1), desc="Epochs", ncols=100)
    for epoch in epoch_bar:
        train_m = train_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, device,
            lambda_supcon, supcon_loss_fn, grad_clip, grad_accum,
            epoch, total_epochs,
        )
        val_m, _ = evaluate(
            model, val_loader, loss_fn, device,
            lambda_supcon, supcon_loss_fn, split="Val",
        )

        epoch_bar.set_postfix(
            tr_loss=f"{train_m['loss']:.4f}",
            val_f1 =f"{val_m['f1_macro']:.4f}",
            val_auc=f"{val_m['auroc'] or 0:.4f}",
        )
        log.info(
            f"Epoch {epoch:3d}/{total_epochs} | "
            f"train loss={train_m['loss']:.4f} f1={train_m['f1_macro']:.4f} "
            f"auroc={train_m['auroc'] or 0:.4f} | "
            f"val   loss={val_m['loss']:.4f} f1={val_m['f1_macro']:.4f} "
            f"auroc={val_m['auroc'] or 0:.4f} auprc={val_m['auprc'] or 0:.4f}"
        )
        log.info(
            f"  val acc={val_m['accuracy']:.4f} bal_acc={val_m['balanced_accuracy']:.4f} "
            f"prec={val_m['precision']:.4f} rec={val_m['recall']:.4f} "
            f"cm={val_m['confusion_matrix']}"
        )

        cur_stop = val_m.get(stop_metric) or 0.0
        if cur_stop > best_stop:
            best_stop  = cur_stop
            no_improve = 0
            save_m = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(save_m.state_dict(), best_ckpt)
            log.info(f"  >> Best model saved (val {stop_metric}={best_stop:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info(
                    f"Early stopping at epoch {epoch} "
                    f"(no improvement for {patience} epochs)"
                )
                break

    # Final evaluation on best checkpoint
    load_m = model.module if isinstance(model, nn.DataParallel) else model
    load_m.load_state_dict(torch.load(best_ckpt, map_location=device))

    log.info("Collecting train embeddings...")
    _, train_meta = evaluate(
        model, train_loader, loss_fn, device,
        lambda_supcon, supcon_loss_fn, split="Train",
    )
    test_m, test_meta = evaluate(
        model, test_loader, loss_fn, device,
        lambda_supcon, supcon_loss_fn, split="Test",
    )
    val_m_final, val_meta = evaluate(
        model, val_loader, loss_fn, device,
        lambda_supcon, supcon_loss_fn, split="Val_final",
    )

    log.info(
        f"\nTest | loss={test_m['loss']:.4f} "
        f"acc={test_m['accuracy']:.4f} bal_acc={test_m['balanced_accuracy']:.4f} "
        f"f1={test_m['f1']:.4f} f1_macro={test_m['f1_macro']:.4f} "
        f"auroc={test_m['auroc'] or 0:.4f} auprc={test_m['auprc'] or 0:.4f}"
    )
    log.info(
        f"  test prec={test_m['precision']:.4f} rec={test_m['recall']:.4f} "
        f"cm={test_m['confusion_matrix']}"
    )

    # Save outputs
    with open(out_dir / "test_results.json", "w") as f:
        json.dump(test_m, f, indent=2)
    with open(out_dir / "confusion_matrix.json", "w") as f:
        json.dump({"labels": ["label_0", "label_1"], "matrix": test_m["confusion_matrix"]},
                  f, indent=2)

    save_predictions(test_meta, out_dir / "test_predictions.csv")
    save_predictions(val_meta,  out_dir / "val_predictions.csv")

    # Embeddings: pair_repr + individual h_wt/h_mut
    save_embeddings(train_meta, out_dir / "train_embeddings.npz")
    save_embeddings(test_meta,  out_dir / "test_embeddings.npz")
    save_embeddings(val_meta,   out_dir / "val_embeddings.npz")

    log.info(f"All outputs saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus",   default=None, help="e.g. '0' or '0,1,2,3'")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    main(cfg, gpus=args.gpus)
