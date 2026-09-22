"""
V7: Frozen ESM2 + eSIG-Net Module II — Calibrated BCE Discriminator

Root-cause analysis of LoRA failure (training log evidence):
  1. Val sensitivity FIXED at 0.705 (91/129) for 5 epochs, then collapses to 0.016.
     → The 91 val misloc1 correctly identified come from site encoding features
       (residue-level chemical change), NOT from learned LoRA representations.
       LoRA adds nothing in early epochs; in later epochs it HURTS by overfitting
       to training gene-specific patterns (gene-level split: 0 gene overlap).
  2. Val BCE loss increases monotonically while val AUROC slightly improves.
     → Pure logit scale inflation: unconstrained sigmoid logits grow → BCE
       increases even when ranking improves. AUROC is scale-invariant; BCE is not.
  3. Test result (best ckpt): confusion [[293,0],[96,1]], sensitivity=0.010.
     → Model predicts almost everything as misloc0 after calibration collapse.

Fixes:
  A. Freeze ESM2 completely — site encoding via frozen residues is the true signal.
     1791 pairs × 643 genes (avg 2.8 pairs/gene) cannot train LoRA r=16 (2.7M params).
  B. Label smoothing = 0.15 — penalizes extreme logit scale, keeps calibration stable.
  C. Smaller discriminator: disc_in=656 → Linear(656→128) → Linear(128→1).
     Reduces capacity to match data size; forces generalization over memorization.
  D. Higher dropout (0.4) + weight decay on discriminator only.
  E. Early stopping on val_auprc (more sensitive to calibration than val_auroc).
     AUPRC degrades when sensitivity collapses; AUROC does not.

Final loss: L = BCE(logit / T, label_smoothed)  where T=1.0 (temp scaling placeholder)
"""

import argparse
import csv
import json
import logging
import os
import re
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.decomposition import PCA
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, accuracy_score,
    roc_auc_score, average_precision_score,
)

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))
from transformers import AutoModel, AutoTokenizer
# LoRA no longer used — ESM2 is frozen

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)

LOCATION_MAP = {
    "cytoplasm": 0, "ER": 1, "nucleus": 2, "mitochondria": 3,
    "plasma_membrane": 4, "Golgi": 5, "vesicles": 6,
    "Vesicles": 6, "cytoskeleton": 7,
}
LOCATION_NAMES = ["cytoplasm", "ER", "nucleus", "mitochondria",
                  "plasma_membrane", "Golgi", "vesicles", "cytoskeleton"]


# ── Mutation parsing ──────────────────────────────────────────────────────────

def parse_mutation(mutation_str):
    m = re.match(r'^([A-Za-z])(\d+)([A-Za-z])$', mutation_str.strip())
    if not m:
        return None
    return m.group(1).upper(), int(m.group(2)) - 1, m.group(3).upper()


# ── Model ─────────────────────────────────────────────────────────────────────

class MutLocV7(nn.Module):
    """
    Frozen ESM2 + eSIG-Net Module II discriminator.

    ESM2 is frozen (no LoRA). Site encoding is the primary discriminative signal.
    Discriminator is intentionally small (656→128→1) to prevent overfitting on
    1791 training pairs with 0 gene overlap to val/test.
    """

    def __init__(self, model_path, hidden=1280, proj_dim=256,
                 site_dim=128, llr_dim=16, dropout=0.4, site_dropout=0.3):
        super().__init__()

        # ── Frozen ESM2 (no LoRA) ─────────────────────────────────────────────
        log.info("Loading ESM2 (frozen, no LoRA)...")
        self.esm = AutoModel.from_pretrained(str(model_path))
        for p in self.esm.parameters():
            p.requires_grad = False
        self.esm.eval()
        self.hidden = hidden
        self.site_dropout_p = site_dropout

        # ── Shared sequence projector ─────────────────────────────────────────
        self.seq_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── Mutation-site encoding (eSIG-Net Module II) ───────────────────────
        self.site_mlp = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, site_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ── LLR feature ───────────────────────────────────────────────────────
        self.llr_enc = nn.Sequential(
            nn.Linear(1, llr_dim),
            nn.GELU(),
        )

        # ── Discriminator (small: prevents over-parameterization) ─────────────
        # Input: cat([delta_proj, abs_delta_proj, e_site, e_llr]) = 256+256+128+16=656
        disc_in = 2 * proj_dim + site_dim + llr_dim
        self.discriminator = nn.Sequential(
            nn.LayerNorm(disc_in),
            nn.Linear(disc_in, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.misloc_head = nn.Linear(128, 1)

        # ── Location head (diagnostic only) ──────────────────────────────────
        self.loc_head = nn.Linear(proj_dim, 8)

    # ------------------------------------------------------------------
    def _mean_pool(self, out, attention_mask):
        h    = out.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        return (h * mask).sum(1) / mask.sum(1).clamp(min=1e-8)

    @torch.no_grad()
    def _encode_seq(self, input_ids, attention_mask):
        """Frozen ESM2 mean-pool; residues also no-grad for efficiency."""
        self.esm.eval()
        out      = self.esm(input_ids=input_ids, attention_mask=attention_mask)
        h_pool   = self._mean_pool(out, attention_mask)
        residues = out.last_hidden_state
        return h_pool, residues

    # ------------------------------------------------------------------
    def forward(self, wt_ids, wt_mask, mut_ids, mut_mask,
                mut_pos=None, has_site=None, llr=None,
                emb_noise_sigma=0.0):
        B      = wt_ids.shape[0]
        device = wt_ids.device

        # ① Frozen ESM2 (no gradients through backbone)
        h_wt,  residues_wt  = self._encode_seq(wt_ids,  wt_mask)
        h_mut, residues_mut = self._encode_seq(mut_ids, mut_mask)

        # ② Embedding noise (mild regularization on frozen embeddings)
        if self.training and emb_noise_sigma > 0:
            h_wt  = h_wt  + torch.randn_like(h_wt)  * emb_noise_sigma
            h_mut = h_mut + torch.randn_like(h_mut) * emb_noise_sigma

        # ③ Shared projection -> compact delta features
        h_wt_proj  = self.seq_proj(h_wt)    # [B, 256]
        h_mut_proj = self.seq_proj(h_mut)   # [B, 256]
        delta_proj     = h_mut_proj - h_wt_proj  # [B, 256]
        abs_delta_proj = delta_proj.abs()         # [B, 256]

        # ⑤ Mutation-site encoding (Module II, residues detached)
        if mut_pos is not None:
            T = residues_wt.shape[1]
            token_pos = (mut_pos + 1).clamp(0, T - 1)
            idx = torch.arange(B, device=device)
            delta_site_raw = (residues_mut[idx, token_pos]
                              - residues_wt[idx, token_pos]).abs()

            if has_site is not None:
                delta_site_raw = delta_site_raw * has_site.float().unsqueeze(-1)

            if self.training and self.site_dropout_p > 0:
                keep = torch.bernoulli(
                    torch.full((B, 1), 1 - self.site_dropout_p, device=device)
                )
                delta_site_raw = delta_site_raw * keep

            e_site = self.site_mlp(delta_site_raw)
        else:
            e_site = torch.zeros(B, self.site_mlp[-2].out_features, device=device)

        # ⑥ LLR feature
        if llr is not None:
            e_llr = self.llr_enc(llr.float().view(B, 1))
        else:
            e_llr = self.llr_enc(torch.zeros(B, 1, device=device))

        # ⑦ Discriminator
        disc_in      = torch.cat([delta_proj, abs_delta_proj, e_site, e_llr], dim=-1)
        h_disc       = self.discriminator(disc_in)
        misloc_logit = self.misloc_head(h_disc)  # [B, 1]

        # ⑧ Location head (diagnostic only)
        loc_logit = self.loc_head(h_mut_proj)    # [B, 8]

        return misloc_logit, loc_logit, h_wt, h_mut, h_wt_proj, h_mut_proj

    def print_trainable(self):
        total  = sum(p.numel() for p in self.parameters())
        train_ = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info(f"Parameters: {total:,} total | {train_:,} trainable ({100*train_/total:.2f}%)")


# ── Dataset ───────────────────────────────────────────────────────────────────

class PairV7Dataset(Dataset):
    def __init__(self, rows):
        self.samples = rows

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PairV7Collator:
    def __init__(self, tokenizer, max_length=1022):
        self.tok        = tokenizer
        self.max_length = max_length
        self.pad_id     = tokenizer.pad_token_id

    def _tokenize(self, seqs):
        enc_list = [
            self.tok(s, truncation=True, max_length=self.max_length,
                     padding=False, return_tensors=None)
            for s in seqs
        ]
        max_len = max(len(e["input_ids"]) for e in enc_list)
        ids, masks = [], []
        for e in enc_list:
            pad = max_len - len(e["input_ids"])
            ids.append(e["input_ids"]        + [self.pad_id] * pad)
            masks.append(e["attention_mask"] + [0]           * pad)
        return (torch.tensor(ids,   dtype=torch.long),
                torch.tensor(masks, dtype=torch.long))

    def __call__(self, features):
        wt_ids,  wt_mask  = self._tokenize([f["wt_seq"]  for f in features])
        mut_ids, mut_mask = self._tokenize([f["mut_seq"] for f in features])
        return {
            "wt_input_ids":       wt_ids,
            "wt_attention_mask":  wt_mask,
            "mut_input_ids":      mut_ids,
            "mut_attention_mask": mut_mask,
            "label":      torch.tensor([f["label"]     for f in features], dtype=torch.float),
            "mut_loc":    torch.tensor([f["mut_loc"]   for f in features], dtype=torch.long),
            "mut_pos":    torch.tensor([f["mut_pos"]   for f in features], dtype=torch.long),
            "llr":        torch.tensor([f["llr"]       for f in features], dtype=torch.float),
            "gene":       [f["gene"]      for f in features],
            "mutation":   [f["mutation"]  for f in features],
            "pair_type":  [f["pair_type"] for f in features],
        }


def load_llr_map(llr_path):
    if llr_path is None or not Path(llr_path).exists():
        return {}
    llr_map = {}
    with open(llr_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("parseable", "True") == "True":
                llr_map[(r["gene"], r["variant"])] = float(r["llr"])
    log.info(f"Loaded {len(llr_map)} LLR scores")
    return llr_map


def load_pair_rows_v7(pair_dir, llr_path=None):
    """
    Load V3 pair CSVs enriched with mut_pos, llr, and location labels.
    Pair CSV columns: gene, variant, mutation, wt_sequence, mut_sequence,
                      wt_primary_location, mut_primary_location,
                      primary_location, label, split, pair_type
    """
    llr_map = load_llr_map(llr_path)
    pair_dir = Path(pair_dir)

    rows_out = []
    for fname in ("train_pairs.csv", "valid_pairs.csv", "test_pairs.csv"):
        fpath = pair_dir / fname
        if not fpath.exists():
            log.warning(f"Pair file not found: {fpath}")
            continue
        with open(fpath, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                wt_seq  = r["wt_sequence"].strip()
                mut_seq = r["mut_sequence"].strip()
                if not wt_seq or not mut_seq:
                    continue

                mut_loc = LOCATION_MAP.get(r.get("primary_location", ""), -1)
                if mut_loc < 0:
                    continue

                gene      = r["gene"]
                variant   = r["variant"]
                mutation  = r["mutation"].strip()
                pair_type = r.get("pair_type", "ref_mut")
                label     = int(r["label"])
                split     = r["split"]

                # Parse mutation position (0-indexed)
                parsed = parse_mutation(mutation)
                if parsed is not None:
                    _, mut_pos, _ = parsed
                    llr = llr_map.get((gene, variant), 0.0)
                else:
                    mut_pos = -1
                    llr = 0.0

                rows_out.append({
                    "wt_seq":   wt_seq,
                    "mut_seq":  mut_seq,
                    "mut_loc":  mut_loc,
                    "label":    label,
                    "mut_pos":  mut_pos,
                    "llr":      llr,
                    "gene":     gene,
                    "variant":  variant,
                    "mutation": mutation,
                    "split":    split,
                    "pair_type": pair_type,
                })

    return rows_out


def compute_loc_weights(rows, split="train"):
    counts = Counter(r["mut_loc"] for r in rows if r["split"] == split)
    total  = sum(counts.values())
    return torch.tensor([
        total / (8 * max(counts.get(c, 1), 1)) for c in range(8)
    ], dtype=torch.float)


def build_loaders_v7(rows, tokenizer, batch_size=32, max_length=1022,
                     num_workers=4):
    collator = PairV7Collator(tokenizer, max_length=max_length)
    loaders  = {}
    for split in ("train", "valid", "test"):
        split_rows = [r for r in rows if r["split"] == split]
        loaders[split] = DataLoader(
            PairV7Dataset(split_rows),
            batch_size=batch_size, shuffle=(split == "train"),
            num_workers=num_workers, pin_memory=True, collate_fn=collator,
        )
    return loaders["train"], loaders["valid"], loaders["test"]


# ── Forward ───────────────────────────────────────────────────────────────────

def forward_v7(model, batch, discrim_fn, device,
               emb_noise_sigma=0.0, label_smooth=0.0):
    """L = BCE(logit, soft_label) where soft_label = (1-ε)*hard + ε/2."""
    wt_ids   = batch["wt_input_ids"].to(device)
    wt_mask  = batch["wt_attention_mask"].to(device)
    mut_ids  = batch["mut_input_ids"].to(device)
    mut_mask = batch["mut_attention_mask"].to(device)
    labels   = batch["label"].to(device)
    mut_loc  = batch["mut_loc"].to(device)
    llr      = batch["llr"].to(device)

    mut_pos_raw = batch["mut_pos"].to(device)
    has_site    = (mut_pos_raw >= 0)
    mut_pos     = mut_pos_raw.clamp(min=0)

    misloc_logit, loc_logit, h_wt, h_mut, h_wt_proj, h_mut_proj = model(
        wt_ids, wt_mask, mut_ids, mut_mask,
        mut_pos=mut_pos, has_site=has_site, llr=llr,
        emb_noise_sigma=emb_noise_sigma,
    )

    # Label smoothing: soft targets prevent logit scale from growing unboundedly
    if label_smooth > 0:
        soft_labels = labels * (1 - label_smooth) + 0.5 * label_smooth
    else:
        soft_labels = labels

    L_discrim = discrim_fn(misloc_logit.squeeze(-1), soft_labels)
    bd = {"discrim": float(L_discrim)}

    return L_discrim, misloc_logit.squeeze(-1), labels, loc_logit, mut_loc, \
           h_wt, h_mut, h_wt_proj, h_mut_proj, bd


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_misloc_metrics(logits, labels):
    if len(logits) == 0:
        return {}
    from sklearn.metrics import (confusion_matrix, precision_score,
                                  recall_score, matthews_corrcoef)
    probs  = torch.sigmoid(torch.tensor(logits)).numpy()
    preds  = (probs >= 0.5).astype(int)
    labels = np.array(labels)

    # Confusion matrix: [[TN, FP], [FN, TP]]
    try:
        cm = confusion_matrix(labels, preds, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        sensitivity = float(tp / max(tp + fn, 1))  # recall for misloc1
        specificity = float(tn / max(tn + fp, 1))  # recall for misloc0
        precision   = float(tp / max(tp + fp, 1))
    except Exception:
        tn = fp = fn = tp = 0
        sensitivity = specificity = precision = 0.0

    m = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "sensitivity":       sensitivity,
        "specificity":       specificity,
        "precision":         precision,
        "f1_misloc1":        float(f1_score(labels, preds, pos_label=1, zero_division=0)),
        "accuracy":          float(accuracy_score(labels, preds)),
        "confusion_matrix":  [[int(tn), int(fp)], [int(fn), int(tp)]],
    }
    try:
        m["mcc"]   = float(matthews_corrcoef(labels, preds))
        m["auroc"] = float(roc_auc_score(labels, probs))
        m["auprc"] = float(average_precision_score(labels, probs))
    except Exception:
        m["mcc"] = m["auroc"] = m["auprc"] = None
    return m


def compute_loc_metrics_v7(logits, labels):
    probs  = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    preds  = probs.argmax(-1)
    labels = np.array(labels)
    m = {
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_macro":          float(f1_score(labels, preds, average="macro", zero_division=0)),
    }
    try:
        from sklearn.preprocessing import label_binarize
        yb = label_binarize(labels, classes=list(range(8)))
        m["auroc_macro"] = float(roc_auc_score(yb, probs, average="macro", multi_class="ovr"))
    except Exception:
        m["auroc_macro"] = None
    return m


def compute_cd_stats(h_wt_list, h_mut_list, labels):
    """||delta|| distribution by misloc label."""
    d0 = [np.linalg.norm(np.array(hm) - np.array(hw))
          for hw, hm, l in zip(h_wt_list, h_mut_list, labels) if l == 0]
    d1 = [np.linalg.norm(np.array(hm) - np.array(hw))
          for hw, hm, l in zip(h_wt_list, h_mut_list, labels) if l == 1]
    return {
        "misloc0_delta_mean": float(np.mean(d0)) if d0 else None,
        "misloc1_delta_mean": float(np.mean(d1)) if d1 else None,
        "separation_ratio":   float(np.mean(d1) / np.mean(d0))
                              if d0 and d1 and np.mean(d0) > 0 else None,
    }


# ── Training / Evaluation loops ───────────────────────────────────────────────

def run_epoch(model, loader, optimizer, scheduler,
              discrim_fn, device, emb_noise_sigma, label_smooth,
              grad_clip, grad_accum, epoch, total_epochs,
              train=True):
    model.train() if train else model.eval()

    total_loss = 0.0
    sums = {"discrim": 0.}
    all_misloc_logits, all_misloc_labels = [], []
    all_loc_logits, all_loc_labels       = [], []
    all_h_wt, all_h_mut, all_labels_cd   = [], [], []
    all_proj_wt, all_proj_mut            = [], []

    ctx = tqdm(loader,
               desc=f"{'Train' if train else 'Val  '} [{epoch}/{total_epochs}]",
               ncols=115, leave=False)
    if train:
        optimizer.zero_grad()

    for step, batch in enumerate(ctx):
        if train:
            loss, ml_logit, ml_label, loc_logit, loc_label, h_wt, h_mut, \
                h_wt_proj, h_mut_proj, bd = forward_v7(
                    model, batch, discrim_fn, device,
                    emb_noise_sigma, label_smooth,
                )
            (loss / grad_accum).backward()
            if (step + 1) % grad_accum == 0 or (step + 1) == len(loader):
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
        else:
            with torch.no_grad():
                loss, ml_logit, ml_label, loc_logit, loc_label, h_wt, h_mut, \
                    h_wt_proj, h_mut_proj, bd = forward_v7(
                        model, batch, discrim_fn, device,
                        0.0, label_smooth,
                    )

        total_loss += loss.item()
        for k, v in bd.items():
            sums[k] += v

        all_misloc_logits.extend(ml_logit.detach().cpu().tolist())
        all_misloc_labels.extend(ml_label.cpu().tolist())
        all_loc_logits.extend(loc_logit.detach().cpu().tolist())
        all_loc_labels.extend(loc_label.cpu().tolist())
        all_h_wt.extend(h_wt.detach().cpu().tolist())
        all_h_mut.extend(h_mut.detach().cpu().tolist())
        all_labels_cd.extend(ml_label.cpu().tolist())
        all_proj_wt.extend(h_wt_proj.detach().cpu().tolist())
        all_proj_mut.extend(h_mut_proj.detach().cpu().tolist())

        ctx.set_postfix(loss=f"{loss.item():.3f}")

    n = len(loader)
    out = {
        "loss":         total_loss / n,
        "loss_discrim": sums["discrim"] / n,
        "misloc":       compute_misloc_metrics(all_misloc_logits, all_misloc_labels),
        "loc":          compute_loc_metrics_v7(all_loc_logits, all_loc_labels),
        "cd_stats_raw": compute_cd_stats(all_h_wt, all_h_mut, all_labels_cd),
        "cd_stats_proj": compute_cd_stats(all_proj_wt, all_proj_mut, all_labels_cd),
    }
    return out


# ── Training curves PDF ───────────────────────────────────────────────────────

def _plot_curves(history, out_dir):
    pdf = PdfPages(str(out_dir / "training_curves.pdf"))
    ep = [h["epoch"] for h in history]

    def panel(ax, keys, labels, title, ylabel, hl=None):
        for key, label in zip(keys, labels):
            ax.plot(ep, [h.get(key, 0) or 0 for h in history],
                    marker="o", ms=3, label=label)
        if hl is not None:
            ax.axhline(hl, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    # Page 1: Loss
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("V7 (eSIG-Net) Training — Loss", fontsize=12)
    panel(axes[0, 0], ["tr_loss", "va_loss"], ["Train", "Val"], "Total Loss", "Loss")
    panel(axes[0, 1], ["tr_discrim"],
          ["Discrim BCE"],
          "Train Loss (L_discrim only)", "Loss")
    panel(axes[1, 0], ["tr_auc", "va_auc"],
          ["Train", "Val"], "Misloc AUROC (early-stop metric)", "AUROC", hl=0.5)
    panel(axes[1, 1], ["tr_ba", "va_ba"],
          ["Train", "Val"], "Misloc Balanced Accuracy", "BA", hl=0.5)
    plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # Page 2: Key metrics
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("V7 (Pure BCE) Training — Key Metrics", fontsize=12)
    panel(axes[0, 0], ["tr_auprc", "va_auprc"],
          ["Train", "Val"], "Misloc AUPRC", "AUPRC")
    panel(axes[0, 1], ["tr_sensitivity", "va_sensitivity",
                        "tr_specificity", "va_specificity"],
          ["Train Sensitivity", "Val Sensitivity",
           "Train Specificity", "Val Specificity"],
          "Sensitivity & Specificity", "Score", hl=0.5)
    panel(axes[1, 0], ["tr_cd_sep_raw", "va_cd_sep_raw"],
          ["Train raw", "Val raw"],
          "Delta Separation Ratio (raw ESM2)\n"
          "misloc1_delta/misloc0_delta (diagnostic)",
          "Ratio", hl=1.0)
    panel(axes[1, 1], ["tr_cd_sep_proj", "va_cd_sep_proj"],
          ["Train proj", "Val proj"],
          "Delta Separation Ratio (seq_proj space)\n"
          "diagnostic: monitors embedding separation",
          "Ratio", hl=1.0)
    plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    pdf.close()
    log.info(f"Training curves -> {out_dir / 'training_curves.pdf'}")


# ── Mutation-arrow embedding visualization ────────────────────────────────────

@torch.no_grad()
def _extract_pair_embeddings(model, rows, tokenizer, batch_size, max_length, device):
    """Extract (h_wt, h_mut, h_wt_proj, h_mut_proj) for all pairs."""
    collator  = PairV7Collator(tokenizer, max_length=max_length)
    ds = PairV7Dataset(rows)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=0, collate_fn=collator)

    all_h_wt, all_h_mut = [], []
    all_proj_wt, all_proj_mut = [], []

    model.eval()
    for batch in tqdm(dl, desc="Extracting embeddings", ncols=100, leave=False):
        wt_ids  = batch["wt_input_ids"].to(device)
        wt_mask = batch["wt_attention_mask"].to(device)
        mut_ids = batch["mut_input_ids"].to(device)
        mut_mask= batch["mut_attention_mask"].to(device)
        llr     = batch["llr"].to(device)
        mpr     = batch["mut_pos"].to(device)
        has_s   = (mpr >= 0)
        mp      = mpr.clamp(min=0)

        _, _, h_wt, h_mut, h_wt_proj, h_mut_proj = model(
            wt_ids, wt_mask, mut_ids, mut_mask,
            mut_pos=mp, has_site=has_s, llr=llr,
        )
        all_h_wt.append(h_wt.cpu().numpy())
        all_h_mut.append(h_mut.cpu().numpy())
        all_proj_wt.append(h_wt_proj.cpu().numpy())
        all_proj_mut.append(h_mut_proj.cpu().numpy())

    return (np.concatenate(all_h_wt),  np.concatenate(all_h_mut),
            np.concatenate(all_proj_wt), np.concatenate(all_proj_mut))


def plot_mutation_arrows(model, all_rows, tokenizer, batch_size,
                         max_length, device, out_dir):
    """
    PCA-based arrow visualization: ref -> mut embedding shift per pair.

    - Only ref_mut pairs visualized (as requested).
    - Arrow color: green (misloc0), red (misloc1).
    - Expected: misloc1 arrows longer than misloc0 after successful training.
    - Separate panels per split; projected space shared across all splits.
    """
    ref_mut_rows = [r for r in all_rows if r["pair_type"] == "ref_mut"]
    if not ref_mut_rows:
        log.warning("No ref_mut pairs found for arrow visualization")
        return

    log.info(f"Arrow visualization: {len(ref_mut_rows)} ref_mut pairs...")

    h_wt_all, h_mut_all, _, _ = _extract_pair_embeddings(
        model, ref_mut_rows, tokenizer, batch_size, max_length, device
    )

    # Fit PCA on all embeddings (wt + mut combined) for consistent projection
    all_embs = np.concatenate([h_wt_all, h_mut_all], axis=0).astype(np.float32)
    # Reduce to 50 first, then 2D (faster, better quality)
    n_pc = min(50, all_embs.shape[0] - 1, all_embs.shape[1])
    pca50 = PCA(n_components=n_pc, random_state=42)
    all_50 = pca50.fit_transform(all_embs)
    pca2  = PCA(n_components=2, random_state=42)
    all_2d = pca2.fit_transform(all_50)

    N = len(ref_mut_rows)
    z_wt  = all_2d[:N]
    z_mut = all_2d[N:]
    labels = np.array([r["label"] for r in ref_mut_rows])

    # Compute separation statistics
    dists = np.linalg.norm(z_mut - z_wt, axis=1)
    d0_mean = float(dists[labels == 0].mean()) if (labels == 0).any() else 0
    d1_mean = float(dists[labels == 1].mean()) if (labels == 1).any() else 0
    sep_ratio = d1_mean / max(d0_mean, 1e-8)

    # Variance explained
    var_exp = sum(pca2.explained_variance_ratio_) * 100

    pdf = PdfPages(str(out_dir / "mutation_arrow_embeddings.pdf"))

    for split in ("train", "valid", "test", "all"):
        if split == "all":
            idx = np.arange(N)
        else:
            idx = np.array([i for i, r in enumerate(ref_mut_rows)
                            if r["split"] == split])
        if len(idx) == 0:
            continue

        fig, ax = plt.subplots(figsize=(9, 8))
        n_ml0 = (labels[idx] == 0).sum()
        n_ml1 = (labels[idx] == 1).sum()

        for i in idx:
            x0, y0 = z_wt[i]
            x1, y1 = z_mut[i]
            lbl = labels[i]
            color = "#d62728" if lbl == 1 else "#2ca02c"  # red / green
            alpha = 0.55 if lbl == 1 else 0.35
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", color=color,
                                        lw=0.7, alpha=alpha))

        # Scatter wt points (blue)
        ax.scatter(z_wt[idx, 0], z_wt[idx, 1], c="tab:blue",
                   s=12, alpha=0.6, zorder=3, label="WT ref")
        # Scatter mut misloc0 (green)
        ml0_idx = idx[labels[idx] == 0]
        if len(ml0_idx) > 0:
            ax.scatter(z_mut[ml0_idx, 0], z_mut[ml0_idx, 1],
                       c="#2ca02c", s=12, alpha=0.7, zorder=3,
                       label=f"mut misloc0 (n={n_ml0})")
        # Scatter mut misloc1 (red)
        ml1_idx = idx[labels[idx] == 1]
        if len(ml1_idx) > 0:
            ax.scatter(z_mut[ml1_idx, 0], z_mut[ml1_idx, 1],
                       c="#d62728", s=14, alpha=0.8, zorder=3,
                       marker="*", label=f"mut misloc1 (n={n_ml1})")

        title = (f"V7 Mutation Embedding Arrows — {split} (ref_mut pairs)\n"
                 f"PCA ({var_exp:.1f}% var) | "
                 f"mean arrow: misloc0={d0_mean:.3f}  misloc1={d1_mean:.3f}  "
                 f"sep_ratio={sep_ratio:.2f}")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel(f"PC1"); ax.set_ylabel(f"PC2")
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(True, alpha=0.2)
        plt.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

    pdf.close()
    log.info(f"Arrow plot -> {out_dir / 'mutation_arrow_embeddings.pdf'}")
    log.info(f"  misloc0 arrow mean={d0_mean:.4f}  "
             f"misloc1 arrow mean={d1_mean:.4f}  sep_ratio={sep_ratio:.3f}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg, gpus=None):
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_gpu  = torch.cuda.device_count() if torch.cuda.is_available() else 0
    log.info(f"Device: {device}  n_gpu: {n_gpu}")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ── Data ─────────────────────────────────────────────────────────────
    all_rows  = load_pair_rows_v7(cfg["pair_dir"], cfg.get("llr_path"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])

    for split in ("train", "valid", "test"):
        sp    = [r for r in all_rows if r["split"] == split]
        ml1   = sum(1 for r in sp if r["label"] == 1)
        ref_m = sum(1 for r in sp if r["pair_type"] == "ref_mut")
        log.info(f"  [{split}] n={len(sp)} ref_mut={ref_m} misloc1={ml1} "
                 f"({100*ml1/max(len(sp),1):.1f}%)")

    train_loader, val_loader, test_loader = build_loaders_v7(
        all_rows, tokenizer,
        batch_size  = cfg.get("batch_size", 32),
        max_length  = cfg.get("max_length", 1022),
        num_workers = cfg.get("num_workers", 4),
    )

    # ── Model (frozen ESM2, small discriminator) ───────────────────────────
    model = MutLocV7(
        model_path   = cfg["model_path"],
        proj_dim     = cfg.get("proj_dim",     256),
        site_dim     = cfg.get("site_dim",     128),
        llr_dim      = cfg.get("llr_dim",      16),
        dropout      = cfg.get("dropout",      0.4),
        site_dropout = cfg.get("site_dropout", 0.3),
    ).to(device)
    model.print_trainable()

    if cfg.get("gradient_checkpointing", False):
        model.esm.base_model.enable_gradient_checkpointing()
        log.info("Gradient checkpointing enabled")

    if n_gpu > 1:
        model = nn.DataParallel(model)

    # ── Loss functions ────────────────────────────────────────────────────
    misloc_pos_w  = torch.tensor(cfg.get("misloc_pos_weight", 3.0)).to(device)
    label_smooth  = cfg.get("label_smoothing", 0.15)
    # Soft labels: misloc1 target = 1-ε, misloc0 target = ε
    # This prevents logit scale inflation (penalizes extreme predictions)
    discrim_fn = nn.BCEWithLogitsLoss(pos_weight=misloc_pos_w)
    log.info(f"Loss: BCE(pos_weight={float(misloc_pos_w):.1f}, label_smooth={label_smooth})")
    log.info("  ESM2 frozen (no LoRA). Discriminator only trains on site+delta features.")

    # ── Optimizer (discriminator only; ESM2 frozen) ────────────────────────
    base = model.module if isinstance(model, nn.DataParallel) else model
    trainable = [p for p in base.parameters() if p.requires_grad]
    log.info(f"Trainable params: {sum(p.numel() for p in trainable):,} (discriminator only)")
    optimizer = AdamW(trainable,
                      lr=cfg.get("lr_adapter", 3e-4),
                      weight_decay=cfg.get("weight_decay", 0.01))

    total_epochs    = cfg.get("epochs", 50)
    grad_accum      = cfg.get("grad_accum", 2)
    steps_per_epoch = (len(train_loader) + grad_accum - 1) // grad_accum
    scheduler = CosineAnnealingLR(
        optimizer, T_max=steps_per_epoch * total_epochs,
        eta_min=cfg.get("lr_min", 1e-6),
    )

    emb_noise = cfg.get("emb_noise_sigma", 0.01)

    # ── Training loop ─────────────────────────────────────────────────────
    best_auc   = -1.0
    patience   = cfg.get("patience", 8)
    no_improve = 0
    best_ckpt  = out_dir / "best_model.pt"
    grad_clip  = cfg.get("grad_clip", 1.0)
    history    = []

    log.info(f"Early stopping: val_misloc_auprc  patience={patience}")
    epoch_bar = tqdm(range(1, total_epochs + 1), desc="Epochs", ncols=115)

    for epoch in epoch_bar:
        tr = run_epoch(model, train_loader, optimizer, scheduler,
                       discrim_fn, device, emb_noise, label_smooth,
                       grad_clip, grad_accum, epoch, total_epochs, train=True)

        va = run_epoch(model, val_loader, None, None,
                       discrim_fn, device, 0.0, 0.0,
                       grad_clip, grad_accum, epoch, total_epochs, train=False)

        tr_auc  = tr["misloc"].get("auroc")  or 0
        va_auc  = va["misloc"].get("auroc")  or 0
        va_aprc = va["misloc"].get("auprc")  or 0

        epoch_bar.set_postfix(
            tr_auc=f"{tr_auc:.3f}", va_auprc=f"{va_aprc:.3f}"
        )
        tr_sens = tr["misloc"].get("sensitivity", 0)
        tr_spec = tr["misloc"].get("specificity", 0)
        va_sens = va["misloc"].get("sensitivity", 0)
        va_spec = va["misloc"].get("specificity", 0)
        log.info(
            f"E{epoch:3d}/{total_epochs} | "
            f"tr loss={tr['loss']:.4f}(d={tr['loss_discrim']:.3f}) "
            f"auc={tr_auc:.4f} sens={tr_sens:.3f} spec={tr_spec:.3f} | "
            f"val loss={va['loss']:.4f} auc={va_auc:.4f} "
            f"sens={va_sens:.3f} spec={va_spec:.3f} "
            f"ba={va['misloc'].get('balanced_accuracy',0):.4f}"
        )
        cd_tr_r = tr["cd_stats_raw"];  cd_va_r = va["cd_stats_raw"]
        cd_tr_p = tr["cd_stats_proj"]; cd_va_p = va["cd_stats_proj"]
        log.info(
            f"  cd_sep_raw: tr={cd_tr_r.get('separation_ratio') or 0:.3f} "
            f"va={cd_va_r.get('separation_ratio') or 0:.3f} | "
            f"cd_sep_proj: tr={cd_tr_p.get('separation_ratio') or 0:.3f} "
            f"va={cd_va_p.get('separation_ratio') or 0:.3f}"
        )

        history.append({
            "epoch":          epoch,
            "tr_loss":        tr["loss"],  "va_loss":  va["loss"],
            "tr_discrim":     tr["loss_discrim"],
            "tr_auc":         tr_auc,   "va_auc":   va_auc,
            "tr_ba":          tr["misloc"].get("balanced_accuracy", 0),
            "va_ba":          va["misloc"].get("balanced_accuracy", 0),
            "tr_auprc":       tr["misloc"].get("auprc") or 0,
            "va_auprc":       va["misloc"].get("auprc") or 0,
            "tr_sensitivity": tr_sens, "va_sensitivity": va_sens,
            "tr_specificity": tr_spec, "va_specificity": va_spec,
            "tr_f1":          tr["misloc"].get("f1_misloc1", 0),
            "va_f1":          va["misloc"].get("f1_misloc1", 0),
            "tr_cd_sep_raw":  cd_tr_r.get("separation_ratio") or 0,
            "va_cd_sep_raw":  cd_va_r.get("separation_ratio") or 0,
            "tr_cd_sep_proj": cd_tr_p.get("separation_ratio") or 0,
            "va_cd_sep_proj": cd_va_p.get("separation_ratio") or 0,
        })

        if va_aprc > best_auc:
            best_auc   = va_aprc
            no_improve = 0
            save_m = model.module if isinstance(model, nn.DataParallel) else model
            torch.save(save_m.state_dict(), best_ckpt)
            log.info(f"  >> Best saved (val_misloc_auprc={best_auc:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                log.info(f"Early stopping at epoch {epoch}")
                break

    # ── Save history + curves ──────────────────────────────────────────────
    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    try:
        _plot_curves(history, out_dir)
    except Exception as e:
        log.warning(f"Plotting failed: {e}")

    # ── Test evaluation ────────────────────────────────────────────────────
    load_m = model.module if isinstance(model, nn.DataParallel) else model
    load_m.load_state_dict(torch.load(best_ckpt, map_location=device))

    test_m = run_epoch(model, test_loader, None, None,
                       discrim_fn, device, 0.0, 0.0,
                       grad_clip, grad_accum, 0, 0, train=False)

    log.info(
        f"\nTest | loss={test_m['loss']:.4f} "
        f"auroc={test_m['misloc'].get('auroc') or 0:.4f} "
        f"auprc={test_m['misloc'].get('auprc') or 0:.4f} "
        f"ba={test_m['misloc'].get('balanced_accuracy',0):.4f} "
        f"sensitivity={test_m['misloc'].get('sensitivity',0):.4f} "
        f"specificity={test_m['misloc'].get('specificity',0):.4f} "
        f"mcc={test_m['misloc'].get('mcc') or 0:.4f}"
    )
    log.info(f"  f1_misloc1={test_m['misloc'].get('f1_misloc1',0):.4f} "
             f"confusion_matrix={test_m['misloc'].get('confusion_matrix')}")
    log.info(f"  cd_sep_raw={test_m['cd_stats_raw'].get('separation_ratio') or 0:.3f} "
             f"cd_sep_proj={test_m['cd_stats_proj'].get('separation_ratio') or 0:.3f}")

    with open(out_dir / "test_results.json", "w") as f:
        json.dump(test_m, f, indent=2, default=lambda x: None)

    # ── Mutation arrow embedding visualization ─────────────────────────────
    log.info("Generating mutation-arrow embedding visualization...")
    base_m = model.module if isinstance(model, nn.DataParallel) else model
    base_m.eval()
    try:
        plot_mutation_arrows(
            base_m, all_rows, tokenizer,
            cfg.get("batch_size", 32),
            cfg.get("max_length", 1022),
            device, out_dir,
        )
    except Exception as e:
        log.warning(f"Arrow visualization failed: {e}")

    # ── Export LoRA-tuned embeddings ───────────────────────────────────────
    log.info("Exporting LoRA-tuned embeddings for all pairs...")
    collator = PairV7Collator(tokenizer, cfg.get("max_length", 1022))
    all_ds = PairV7Dataset(all_rows)
    all_dl = DataLoader(all_ds, batch_size=cfg.get("batch_size", 32),
                        shuffle=False, num_workers=0, collate_fn=collator)

    all_embs_wt, all_embs_mut, all_preds = [], [], []
    with torch.no_grad():
        for batch in tqdm(all_dl, desc="Exporting", ncols=100, leave=False):
            wt_ids  = batch["wt_input_ids"].to(device)
            wt_mask = batch["wt_attention_mask"].to(device)
            mut_ids = batch["mut_input_ids"].to(device)
            mut_mask= batch["mut_attention_mask"].to(device)
            llr     = batch["llr"].to(device)
            mpr     = batch["mut_pos"].to(device)
            has_s   = (mpr >= 0)
            mp      = mpr.clamp(min=0)
            ml_logit, _, h_wt, h_mut, _, _ = base_m(
                wt_ids, wt_mask, mut_ids, mut_mask,
                mut_pos=mp, has_site=has_s, llr=llr,
            )
            all_embs_wt.append(h_wt.cpu().numpy())
            all_embs_mut.append(h_mut.cpu().numpy())
            all_preds.append(torch.sigmoid(ml_logit).cpu().numpy())

    np.savez_compressed(
        out_dir / "pair_embeddings_lora.npz",
        h_wt         = np.concatenate(all_embs_wt),
        h_mut        = np.concatenate(all_embs_mut),
        misloc_prob  = np.concatenate(all_preds),
        labels       = np.array([r["label"]     for r in all_rows]),
        genes        = np.array([r["gene"]      for r in all_rows]),
        mutations    = np.array([r["mutation"]  for r in all_rows]),
        pair_types   = np.array([r["pair_type"] for r in all_rows]),
        splits       = np.array([r["split"]     for r in all_rows]),
        mut_locs     = np.array([r["mut_loc"]   for r in all_rows]),
    )
    log.info(f"All outputs saved to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus",   default=None)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, gpus=args.gpus)
