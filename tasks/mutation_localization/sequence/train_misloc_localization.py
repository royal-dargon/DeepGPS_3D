#!/usr/bin/env python
"""
train_v9_condloc.py — Stage B of the two-stage cascade.

Conditional 8-class predictor: P(mut_loc | mut_seq, wt_loc, mut_pos).

Why conditional on wt_loc:
  * Inference always has wt_loc available (read from test_pairs.csv).
  * Most samples are misloc0 (mut_loc == wt_loc, ~88%). Without wt_loc input,
    the model cannot decide "should I copy or jump". With wt_loc, the model
    learns a conditional residual: when to stay, when to jump, where to jump.

Architecture:
  mut_seq → frozen ESM2 → residues [L,1280]
         ├→ mean-pool                  → h_global [1280]
         └→ Gaussian attn at mut_pos   → h_local  [1280]
  wt_loc →  Embedding(8, 64)           → e_wtloc  [64]
  loc_anchors[wt_loc]  (learnable)     → a        [1280]
  feat = head(cat[h_global, h_local, h_global − a, e_wtloc])
  logits = classifier(feat)              [B, 8]

Loss:
  L = mean(sw × FocalLoss(γ=2, α=sqrt_inverse))
    + 0.05 × CenterLoss(feat, target ∈ {nuc, cyto})
    + 0.10 × ConsLoss(misloc0: 1 − P(loc = wt_loc))^2
  sw = (4 if mut_loc ≠ wt_loc else 1) × (1.5 if mut_loc ∈ {nuc, cyto} else 1)

Key: misloc1 ≡ (mut_loc ≠ wt_loc), defined directly from labels (no `label` column).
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
from matplotlib.backends.backend_pdf import PdfPages

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, accuracy_score,
    confusion_matrix, classification_report,
)

_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(_ROOT))
from transformers import AutoModel, AutoTokenizer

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
N_CLASSES = 8
CYTO_IDX, NUC_IDX = 0, 2


# ── Mutation parsing ──────────────────────────────────────────────────────────

def parse_mutation(s):
    m = re.match(r'^([A-Za-z])(\d+)([A-Za-z])$', s.strip())
    if not m:
        return None
    return m.group(1).upper(), int(m.group(2)) - 1, m.group(3).upper()


# ── Model ─────────────────────────────────────────────────────────────────────

class MutLocV9(nn.Module):
    """
    Frozen ESM2 + conditional head.
    Conditioning: wt_loc (int 0-7), mut_pos (int, optional).

    Site-aware pooling: Gaussian-weighted mean over residues centered at mut_pos.
    Falls back to uniform pooling when mut_pos is invalid.
    """

    def __init__(self, model_path, hidden=1280, wt_loc_dim=64,
                 head_dims=(768, 384), n_classes=N_CLASSES,
                 dropout=0.4, site_pool_init_sigma=20.0):
        super().__init__()
        log.info("Loading ESM2 (frozen)...")
        self.esm = AutoModel.from_pretrained(str(model_path))
        for p in self.esm.parameters():
            p.requires_grad = False
        self.esm.eval()

        self.hidden = hidden
        self.wt_loc_emb  = nn.Embedding(n_classes, wt_loc_dim)
        # Per-class learnable anchor in ESM2 mean-pool space.
        self.loc_anchors = nn.Parameter(torch.randn(n_classes, hidden) * 0.02)
        # Learnable Gaussian σ for site-aware pooling.
        self.site_log_sigma = nn.Parameter(
            torch.tensor(float(np.log(site_pool_init_sigma)))
        )

        feat_in = 3 * hidden + wt_loc_dim
        d1, d2 = head_dims
        self.head = nn.Sequential(
            nn.LayerNorm(feat_in),
            nn.Linear(feat_in, d1), nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(d1),
            nn.Linear(d1, d2),     nn.GELU(), nn.Dropout(dropout), nn.LayerNorm(d2),
        )
        self.classifier = nn.Linear(d2, n_classes)
        self.feat_dim = d2

    @torch.no_grad()
    def _residues(self, ids, mask):
        self.esm.eval()
        out = self.esm(input_ids=ids, attention_mask=mask)
        return out.last_hidden_state    # [B, L, 1280]

    def _site_pool(self, residues, mask, mut_pos, has_site):
        """Gaussian-weighted pool around mut_pos. Falls back to uniform if has_site=False."""
        B, L, _ = residues.shape
        positions = torch.arange(L, device=residues.device).unsqueeze(0).expand(B, -1)  # [B, L]
        # mut_pos is 0-indexed residue position; +1 for ESM2 CLS.
        center = (mut_pos + 1).clamp(0, L - 1).unsqueeze(1).float()
        sigma = torch.exp(self.site_log_sigma).clamp(min=1.0, max=200.0)
        d = (positions.float() - center) / sigma
        gauss = torch.exp(-0.5 * d * d)                            # [B, L]
        # If has_site is False (no mut_pos), use uniform weights.
        gauss = torch.where(has_site.unsqueeze(1), gauss, torch.ones_like(gauss))
        # Mask out padding.
        w = gauss * mask.float()
        w = w / w.sum(1, keepdim=True).clamp(min=1e-8)
        return (residues * w.unsqueeze(-1)).sum(1)                  # [B, 1280]

    def forward(self, ids, mask, wt_loc, mut_pos, has_site,
                emb_noise_sigma=0.0):
        residues = self._residues(ids, mask)

        # Global mean pool
        m = mask.unsqueeze(-1).float()
        h_global = (residues * m).sum(1) / m.sum(1).clamp(min=1e-8)

        # Site-aware local pool
        h_local = self._site_pool(residues, mask, mut_pos, has_site)

        # Optional embedding noise (regularization on frozen embeddings)
        if self.training and emb_noise_sigma > 0:
            h_global = h_global + torch.randn_like(h_global) * emb_noise_sigma
            h_local  = h_local  + torch.randn_like(h_local)  * emb_noise_sigma

        # wt_loc conditioning
        e_wtloc = self.wt_loc_emb(wt_loc)            # [B, 64]
        anchor  = self.loc_anchors[wt_loc]            # [B, 1280]
        h_resid = h_global - anchor                    # "deviation from wt_loc anchor"

        feat = torch.cat([h_global, h_local, h_resid, e_wtloc], dim=-1)
        feat = self.head(feat)
        logits = self.classifier(feat)
        return logits, feat

    def print_trainable(self):
        total = sum(p.numel() for p in self.parameters())
        trn = sum(p.numel() for p in self.parameters() if p.requires_grad)
        log.info(f"Parameters: {total:,} total | {trn:,} trainable ({100*trn/total:.2f}%)")


# ── Dataset ───────────────────────────────────────────────────────────────────

class CondLocDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        return self.rows[idx]


class CondLocCollator:
    def __init__(self, tokenizer, max_length=1022):
        self.tok = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.pad_token_id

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
            ids.append(e["input_ids"] + [self.pad_id] * pad)
            masks.append(e["attention_mask"] + [0] * pad)
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(masks, dtype=torch.long))

    def __call__(self, features):
        ids, mask = self._tokenize([f["mut_seq"] for f in features])
        return {
            "input_ids":      ids,
            "attention_mask": mask,
            "wt_loc":         torch.tensor([f["wt_loc"]   for f in features], dtype=torch.long),
            "mut_loc":        torch.tensor([f["mut_loc"]  for f in features], dtype=torch.long),
            "mut_pos":        torch.tensor([f["mut_pos"]  for f in features], dtype=torch.long),
            "gene":           [f["gene"]    for f in features],
            "variant":        [f["variant"] for f in features],
            "mutation":       [f["mutation"] for f in features],
            "split":          [f["split"]   for f in features],
            "pair_type":      [f["pair_type"] for f in features],
        }


# ── Data loading ──────────────────────────────────────────────────────────────

def load_rows(pair_dir):
    """
    Load V3 ref_mut pairs with mut_loc, wt_loc, mut_pos.
    misloc1 is implicitly (mut_loc != wt_loc); we don't rely on the `label` column.
    """
    pair_dir = Path(pair_dir)
    out = []
    for fname in ("train_pairs.csv", "valid_pairs.csv", "test_pairs.csv"):
        fp = pair_dir / fname
        if not fp.exists():
            continue
        with open(fp, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("pair_type", "") != "ref_mut":
                    continue
                mut_seq = r["mut_sequence"].strip()
                if not mut_seq:
                    continue
                wt_loc  = LOCATION_MAP.get(r.get("wt_primary_location", ""), -1)
                mut_loc = LOCATION_MAP.get(r.get("mut_primary_location", ""), -1)
                if wt_loc < 0 or mut_loc < 0:
                    continue
                parsed = parse_mutation(r["mutation"].strip())
                mut_pos = parsed[1] if parsed is not None else -1
                out.append({
                    "mut_seq":   mut_seq,
                    "wt_loc":    wt_loc,
                    "mut_loc":   mut_loc,
                    "mut_pos":   mut_pos,
                    "gene":      r["gene"],
                    "variant":   r["variant"],
                    "mutation":  r["mutation"].strip(),
                    "pair_type": r.get("pair_type", "ref_mut"),
                    "split":     r["split"],
                })
    return out


def build_loaders(rows, tokenizer, batch_size, max_length, num_workers,
                  sampler_mode="sqrt_inverse",
                  nuc_cyto_boost=1.5,
                  misloc1_boost_sampler=3.0):
    collator = CondLocCollator(tokenizer, max_length=max_length)
    loaders = {}
    for split in ("train", "valid", "test"):
        sp = [r for r in rows if r["split"] == split]
        ds = CondLocDataset(sp)
        if split == "train":
            cnt = Counter(r["mut_loc"] for r in sp)
            if sampler_mode == "inverse":
                base = {c: 1.0 / max(cnt[c], 1) for c in cnt}
            elif sampler_mode == "sqrt_inverse":
                base = {c: 1.0 / (cnt[c] ** 0.5) for c in cnt}
            else:
                base = {c: 1.0 for c in cnt}
            weights = []
            for r in sp:
                w = base.get(r["mut_loc"], 1.0)
                if r["mut_loc"] in (CYTO_IDX, NUC_IDX):
                    w *= nuc_cyto_boost
                if r["mut_loc"] != r["wt_loc"]:
                    w *= misloc1_boost_sampler
                weights.append(w)
            sampler = WeightedRandomSampler(
                torch.tensor(weights, dtype=torch.double),
                num_samples=len(sp), replacement=True,
            )
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=True, collate_fn=collator,
            )
        else:
            loaders[split] = DataLoader(
                ds, batch_size=batch_size, shuffle=False,
                num_workers=num_workers, pin_memory=True, collate_fn=collator,
            )
    return loaders["train"], loaders["valid"], loaders["test"]


def compute_class_weights(rows, mode="sqrt_inverse"):
    cnt = Counter(r["mut_loc"] for r in rows if r["split"] == "train")
    if mode == "inverse":
        w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(N_CLASSES)],
                         dtype=torch.float)
    elif mode == "sqrt_inverse":
        w = torch.tensor([1.0 / (cnt.get(c, 1) ** 0.5) for c in range(N_CLASSES)],
                         dtype=torch.float)
    else:
        w = torch.ones(N_CLASSES)
    return w / w.mean()


# ── Loss ──────────────────────────────────────────────────────────────────────

class FocalLoss(nn.Module):
    """Per-sample multi-class focal loss with α and label smoothing.
    Returns [B] (no reduction)."""
    def __init__(self, alpha, gamma=2.0, smoothing=0.1):
        super().__init__()
        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.smoothing = smoothing

    def forward(self, logits, target):
        n = logits.size(-1)
        logp = F.log_softmax(logits, dim=-1)
        p = logp.exp()
        if self.smoothing > 0:
            soft = torch.full_like(logp, self.smoothing / n)
            soft.scatter_(1, target.unsqueeze(1),
                           1.0 - self.smoothing + self.smoothing / n)
        else:
            soft = F.one_hot(target, n).float()
        alpha = self.alpha[target]
        focal_w = (1 - p.gather(1, target.unsqueeze(1)).squeeze(1)) ** self.gamma
        ce = -(soft * logp).sum(-1)
        return alpha * focal_w * ce


class CenterLoss(nn.Module):
    """Center loss restricted to selected target classes."""
    def __init__(self, n_classes, feat_dim, target_classes=(CYTO_IDX, NUC_IDX)):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(n_classes, feat_dim) * 0.05)
        mask = torch.zeros(n_classes, dtype=torch.bool)
        for c in target_classes:
            mask[c] = True
        self.register_buffer("target_mask", mask)

    def forward(self, feat, target):
        m = self.target_mask[target]
        if not m.any():
            return torch.tensor(0.0, device=feat.device)
        c = self.centers[target[m]]
        h = feat[m]
        return ((h - c) ** 2).sum(-1).mean()


def consistency_loss(logits, wt_loc, mut_loc):
    """For misloc0 samples (mut_loc == wt_loc), encourage P(class = wt_loc) → 1."""
    is_misloc0 = (mut_loc == wt_loc).float()
    if is_misloc0.sum() < 0.5:
        return torch.tensor(0.0, device=logits.device)
    p = F.softmax(logits, dim=-1)
    p_wt = p.gather(1, wt_loc.unsqueeze(1)).squeeze(1)
    return (is_misloc0 * (1.0 - p_wt) ** 2).sum() / is_misloc0.sum().clamp(min=1)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(logits_arr, mut_loc_arr, wt_loc_arr):
    probs = F.softmax(torch.tensor(logits_arr), dim=-1).numpy()
    preds = probs.argmax(-1)
    mut = np.array(mut_loc_arr)
    wt  = np.array(wt_loc_arr)

    ba   = float(balanced_accuracy_score(mut, preds))
    acc  = float(accuracy_score(mut, preds))
    f1_m = float(f1_score(mut, preds, average="macro",
                           labels=list(range(N_CLASSES)), zero_division=0))
    f1_p = f1_score(mut, preds, average=None,
                    labels=list(range(N_CLASSES)), zero_division=0)
    cm = confusion_matrix(mut, preds, labels=list(range(N_CLASSES)))

    cyto_nuc_f1 = 0.5 * (float(f1_p[CYTO_IDX]) + float(f1_p[NUC_IDX]))

    # Stratified by misloc:
    is_m1 = mut != wt
    n_m1 = int(is_m1.sum()); n_m0 = int((~is_m1).sum())
    acc_m1 = float((preds[is_m1] == mut[is_m1]).mean()) if n_m1 > 0 else 0.0
    acc_m0 = float((preds[~is_m1] == mut[~is_m1]).mean()) if n_m0 > 0 else 0.0

    # nucleus-specific recall
    nuc_recall = float(((preds == NUC_IDX) & (mut == NUC_IDX)).sum()
                       / max((mut == NUC_IDX).sum(), 1))
    nuc_recall_m1 = (
        float(((preds[is_m1] == NUC_IDX) & (mut[is_m1] == NUC_IDX)).sum()
              / max((mut[is_m1] == NUC_IDX).sum(), 1))
        if n_m1 > 0 else 0.0
    )

    early = 0.4 * ba + 0.3 * cyto_nuc_f1 + 0.3 * acc_m1
    return {
        "balanced_accuracy": ba,
        "accuracy":          acc,
        "f1_macro":          f1_m,
        "f1_per_class":      {LOCATION_NAMES[i]: float(f1_p[i]) for i in range(N_CLASSES)},
        "cyto_nuc_f1_mean":  cyto_nuc_f1,
        "acc_misloc0":       acc_m0,
        "acc_misloc1":       acc_m1,
        "nucleus_recall":    nuc_recall,
        "nucleus_recall_m1": nuc_recall_m1,
        "n_misloc0":         n_m0,
        "n_misloc1":         n_m1,
        "early_stop_metric": early,
        "confusion_matrix":  cm.tolist(),
        "probs":             probs,
        "preds":             preds.tolist(),
        "labels":            mut.tolist(),
        "wt_locs":           wt.tolist(),
    }


# ── Train / Eval ──────────────────────────────────────────────────────────────

def run_epoch(model, loader, optimizer, scheduler, focal_fn, center_fn,
              cfg, device, epoch, total_epochs, train=True):
    model.train() if train else model.eval()
    total_loss = total_focal = total_cent = total_cons = 0.0
    all_logits, all_mut, all_wt = [], [], []

    desc = f"{'Train' if train else 'Val  '} [{epoch}/{total_epochs}]"
    pbar = tqdm(loader, desc=desc, ncols=115, leave=False)

    sw_m1 = float(cfg.get("sample_w_misloc1", 4.0))
    sw_nc = float(cfg.get("sample_w_nuc_cyto", 1.5))
    cw    = float(cfg.get("center_loss_weight", 0.05))
    cons_w = float(cfg.get("consistency_weight", 0.10))
    grad_clip = float(cfg.get("grad_clip", 1.0))
    emb_noise = float(cfg.get("emb_noise_sigma", 0.005))

    for step, batch in enumerate(pbar):
        ids   = batch["input_ids"].to(device)
        mask  = batch["attention_mask"].to(device)
        wt    = batch["wt_loc"].to(device)
        mut   = batch["mut_loc"].to(device)
        mp_raw = batch["mut_pos"].to(device)
        has_site = (mp_raw >= 0)
        mp = mp_raw.clamp(min=0)

        if train:
            logits, feat = model(ids, mask, wt, mp, has_site,
                                 emb_noise_sigma=emb_noise)
        else:
            with torch.no_grad():
                logits, feat = model(ids, mask, wt, mp, has_site,
                                     emb_noise_sigma=0.0)

        l_per = focal_fn(logits, mut)         # [B]
        sw = torch.where(mut != wt,
                         torch.tensor(sw_m1, device=device),
                         torch.tensor(1.0,   device=device))
        sw = sw * torch.where((mut == NUC_IDX) | (mut == CYTO_IDX),
                              torch.tensor(sw_nc, device=device),
                              torch.tensor(1.0,   device=device))
        L_focal = (sw * l_per).mean()
        L_cent  = center_fn(feat, mut) if center_fn is not None else torch.tensor(0.0, device=device)
        L_cons  = consistency_loss(logits, wt, mut)
        loss = L_focal + cw * L_cent + cons_w * L_cons

        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                      grad_clip)
            optimizer.step()
            scheduler.step()

        total_loss  += float(loss)
        total_focal += float(L_focal)
        total_cent  += float(L_cent)
        total_cons  += float(L_cons)
        all_logits.extend(logits.detach().cpu().tolist())
        all_mut.extend(mut.cpu().tolist())
        all_wt.extend(wt.cpu().tolist())

        pbar.set_postfix(loss=f"{float(loss):.3f}")

    N = max(len(loader), 1)
    metrics = compute_metrics(all_logits, all_mut, all_wt)
    return {
        "loss":        total_loss / N,
        "loss_focal":  total_focal / N,
        "loss_center": total_cent / N,
        "loss_cons":   total_cons / N,
        "metrics":     metrics,
    }


# ── Plotting ──────────────────────────────────────────────────────────────────

def plot_curves(history, out_dir):
    pdf = PdfPages(str(out_dir / "training_curves.pdf"))
    ep = [h["epoch"] for h in history]

    def panel(ax, keys, labels, title, ylabel, hl=None):
        for k, lb in zip(keys, labels):
            ax.plot(ep, [h.get(k, 0) or 0 for h in history], marker="o", ms=3, label=lb)
        if hl is not None:
            ax.axhline(hl, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
        ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle("V9 Conditional 8-class — Loss & Headline", fontsize=12)
    panel(axes[0, 0], ["tr_loss", "va_loss"], ["Train", "Val"], "Total Loss", "Loss")
    panel(axes[0, 1], ["tr_ba", "va_ba"], ["Train", "Val"], "Balanced Accuracy", "BA")
    panel(axes[1, 0], ["tr_acc_m1", "va_acc_m1"], ["Train", "Val"],
          "Misloc1 accuracy (mut_loc != wt_loc)", "Acc")
    panel(axes[1, 1], ["tr_nuc_rec_m1", "va_nuc_rec_m1"], ["Train", "Val"],
          "Misloc1+nucleus recall (key)", "Recall")
    plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # Per-class F1
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, name in enumerate(LOCATION_NAMES):
        ax.plot(ep, [h.get(f"va_f1_{name}", 0) or 0 for h in history],
                marker="o", ms=3, label=name)
    ax.set_title("Val F1 per class"); ax.set_xlabel("Epoch"); ax.set_ylabel("F1")
    ax.legend(fontsize=7, ncol=2, loc="upper left"); ax.grid(True, alpha=0.3)
    plt.tight_layout(); pdf.savefig(fig); plt.close(fig)

    pdf.close()


def plot_confusion(cm, out_path, title):
    fig, ax = plt.subplots(figsize=(7, 6))
    cm = np.array(cm, dtype=np.float64)
    rs = cm.sum(axis=1, keepdims=True); rs[rs == 0] = 1.0
    cmn = cm / rs
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(N_CLASSES)); ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(LOCATION_NAMES, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(LOCATION_NAMES, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            txt = f"{int(cm[i, j])}\n{cmn[i, j]*100:.1f}%"
            color = "white" if cmn[i, j] > 0.5 else "black"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7, color=color)
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.045)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight"); plt.close(fig)


# ── Export predictions ────────────────────────────────────────────────────────

def export_predictions(model, rows, tokenizer, batch_size, max_length, device, out_csv):
    """Write per-sample predictions to CSV."""
    collator = CondLocCollator(tokenizer, max_length)
    ds = CondLocDataset(rows)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False,
                    num_workers=0, collate_fn=collator)

    all_logits, all_mut, all_wt = [], [], []
    meta = []
    model.eval()
    with torch.no_grad():
        for batch in tqdm(dl, desc="Exporting", ncols=100, leave=False):
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            wt    = batch["wt_loc"].to(device)
            mut   = batch["mut_loc"].to(device)
            mp_raw = batch["mut_pos"].to(device)
            has_site = (mp_raw >= 0)
            mp = mp_raw.clamp(min=0)
            logits, _ = model(ids, mask, wt, mp, has_site)
            all_logits.append(logits.cpu().numpy())
            all_mut.extend(mut.cpu().tolist())
            all_wt.extend(wt.cpu().tolist())
            for i, g in enumerate(batch["gene"]):
                meta.append({
                    "gene":      g,
                    "variant":   batch["variant"][i],
                    "mutation":  batch["mutation"][i],
                    "split":     batch["split"][i],
                    "pair_type": batch["pair_type"][i],
                })

    logits = np.concatenate(all_logits, axis=0)
    probs  = F.softmax(torch.tensor(logits), dim=-1).numpy()
    preds  = probs.argmax(-1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["gene", "variant", "mutation", "pair_type", "split",
                  "wt_loc", "wt_loc_name",
                  "gt_mut_loc", "gt_mut_loc_name",
                  "v9_pred_mut_loc", "v9_pred_mut_loc_name"]
        header += [f"prob_{n}" for n in LOCATION_NAMES]
        w.writerow(header)
        for i, m in enumerate(meta):
            w.writerow([
                m["gene"], m["variant"], m["mutation"], m["pair_type"], m["split"],
                int(all_wt[i]),  LOCATION_NAMES[int(all_wt[i])],
                int(all_mut[i]), LOCATION_NAMES[int(all_mut[i])],
                int(preds[i]),   LOCATION_NAMES[int(preds[i])],
            ] + [float(probs[i, c]) for c in range(N_CLASSES)])

    log.info(f"Predictions -> {out_csv}  (n={len(rows)})")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(cfg, gpus=None):
    if gpus:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpus
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(cfg["pair_dir"])
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_path"])

    for split in ("train", "valid", "test"):
        sp = [r for r in rows if r["split"] == split]
        n_m1 = sum(1 for r in sp if r["mut_loc"] != r["wt_loc"])
        cnt = Counter(r["mut_loc"] for r in sp)
        log.info(f"  [{split}] n={len(sp)} misloc1={n_m1}  "
                 + ", ".join(f"{LOCATION_NAMES[c]}={cnt.get(c,0)}" for c in range(N_CLASSES)))

    train_loader, val_loader, test_loader = build_loaders(
        rows, tokenizer,
        batch_size  = cfg.get("batch_size", 16),
        max_length  = cfg.get("max_length", 1022),
        num_workers = cfg.get("num_workers", 4),
        sampler_mode    = cfg.get("sampler_mode", "sqrt_inverse"),
        nuc_cyto_boost  = cfg.get("nuc_cyto_boost", 1.5),
        misloc1_boost_sampler = cfg.get("misloc1_boost_sampler", 3.0),
    )

    model = MutLocV9(
        model_path  = cfg["model_path"],
        hidden      = cfg.get("hidden_dim", 1280),
        wt_loc_dim  = cfg.get("wt_loc_dim", 64),
        head_dims   = tuple(cfg.get("head_dims", [768, 384])),
        n_classes   = N_CLASSES,
        dropout     = cfg.get("dropout", 0.4),
        site_pool_init_sigma = cfg.get("site_pool_init_sigma", 20.0),
    ).to(device)
    model.print_trainable()

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu > 1:
        model = nn.DataParallel(model)

    class_w = compute_class_weights(rows, mode=cfg.get("focal_alpha", "sqrt_inverse")).to(device)
    log.info("class_w: " + ", ".join(f"{LOCATION_NAMES[i]}={class_w[i].item():.3f}"
                                      for i in range(N_CLASSES)))
    focal_fn = FocalLoss(
        alpha=class_w, gamma=cfg.get("focal_gamma", 2.0),
        smoothing=cfg.get("label_smooth", 0.15),
    ).to(device)
    cw = cfg.get("center_loss_weight", 0.05)
    center_fn = (CenterLoss(
        n_classes=N_CLASSES,
        feat_dim=cfg.get("center_loss_feat_dim", 384),
    ).to(device) if cw > 0 else None)

    base = model.module if isinstance(model, nn.DataParallel) else model
    params = [p for p in base.parameters() if p.requires_grad]
    if center_fn is not None:
        params += list(center_fn.parameters())
    optimizer = AdamW(params,
                      lr=float(cfg.get("lr_head", 3e-4)),
                      weight_decay=float(cfg.get("weight_decay", 0.01)))
    total_epochs = cfg.get("epochs", 25)
    scheduler = CosineAnnealingLR(
        optimizer, T_max=len(train_loader) * total_epochs,
        eta_min=float(cfg.get("lr_min", 1e-6)),
    )

    best_score = -1.0
    no_imp     = 0
    patience   = cfg.get("patience", 6)
    best_ckpt  = out_dir / "best_model.pt"
    history    = []

    log.info(f"Early stop: 0.4·val_ba + 0.3·val_cytoNucF1 + 0.3·val_acc_misloc1  patience={patience}")

    for epoch in range(1, total_epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler,
                       focal_fn, center_fn, cfg, device, epoch, total_epochs, train=True)
        va = run_epoch(model, val_loader, optimizer, scheduler,
                       focal_fn, center_fn, cfg, device, epoch, total_epochs, train=False)

        tm, vm = tr["metrics"], va["metrics"]
        log.info(
            f"E{epoch:2d} | tr loss={tr['loss']:.3f} (f={tr['loss_focal']:.3f} "
            f"c={tr['loss_center']:.3f} cons={tr['loss_cons']:.3f}) "
            f"ba={tm['balanced_accuracy']:.4f} acc_m1={tm['acc_misloc1']:.4f} "
            f"nucRec_m1={tm['nucleus_recall_m1']:.4f} | "
            f"va loss={va['loss']:.3f} ba={vm['balanced_accuracy']:.4f} "
            f"acc_m1={vm['acc_misloc1']:.4f} cytoNuc={vm['cyto_nuc_f1_mean']:.4f} "
            f"nucRec_m1={vm['nucleus_recall_m1']:.4f} early={vm['early_stop_metric']:.4f}"
        )

        h = {
            "epoch": epoch,
            "tr_loss": tr["loss"],   "va_loss": va["loss"],
            "tr_focal": tr["loss_focal"], "tr_center": tr["loss_center"], "tr_cons": tr["loss_cons"],
            "va_focal": va["loss_focal"], "va_center": va["loss_center"], "va_cons": va["loss_cons"],
            "tr_ba": tm["balanced_accuracy"], "va_ba": vm["balanced_accuracy"],
            "tr_cyto_nuc": tm["cyto_nuc_f1_mean"], "va_cyto_nuc": vm["cyto_nuc_f1_mean"],
            "tr_acc_m1":   tm["acc_misloc1"],     "va_acc_m1":   vm["acc_misloc1"],
            "tr_acc_m0":   tm["acc_misloc0"],     "va_acc_m0":   vm["acc_misloc0"],
            "tr_nuc_rec":     tm["nucleus_recall"],     "va_nuc_rec":     vm["nucleus_recall"],
            "tr_nuc_rec_m1":  tm["nucleus_recall_m1"],  "va_nuc_rec_m1":  vm["nucleus_recall_m1"],
            "tr_early":    tm["early_stop_metric"],"va_early":    vm["early_stop_metric"],
        }
        for i, name in enumerate(LOCATION_NAMES):
            h[f"tr_f1_{name}"] = tm["f1_per_class"][name]
            h[f"va_f1_{name}"] = vm["f1_per_class"][name]
        history.append(h)

        if vm["early_stop_metric"] > best_score:
            best_score = vm["early_stop_metric"]
            no_imp = 0
            save_m = base
            torch.save({
                "model":  save_m.state_dict(),
                "center": center_fn.state_dict() if center_fn is not None else None,
                "epoch":  epoch,
                "val_early_stop": best_score,
                "val_ba":         vm["balanced_accuracy"],
                "val_acc_m1":     vm["acc_misloc1"],
                "val_nuc_rec_m1": vm["nucleus_recall_m1"],
                "val_cyto_nuc":   vm["cyto_nuc_f1_mean"],
            }, best_ckpt)
            log.info(f"  >> Best saved (early_stop_metric={best_score:.4f})")
        else:
            no_imp += 1
            if no_imp >= patience:
                log.info(f"Early stopping at epoch {epoch}")
                break

    with open(out_dir / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    try:
        plot_curves(history, out_dir)
    except Exception as e:
        log.warning(f"Curve plot failed: {e}")

    # Test
    base = model.module if isinstance(model, nn.DataParallel) else model
    ckpt = torch.load(best_ckpt, map_location=device)
    base.load_state_dict(ckpt["model"])
    if center_fn is not None and ckpt.get("center") is not None:
        center_fn.load_state_dict(ckpt["center"])

    test_r = run_epoch(model, test_loader, optimizer, scheduler,
                        focal_fn, center_fn, cfg, device, 0, 0, train=False)
    tm = test_r["metrics"]
    log.info("\n=== TEST RESULTS (V9 standalone, ie. no Stage A cascade) ===")
    log.info(f"  balanced_accuracy:  {tm['balanced_accuracy']:.4f}")
    log.info(f"  accuracy:           {tm['accuracy']:.4f}")
    log.info(f"  acc_misloc0:        {tm['acc_misloc0']:.4f} (n={tm['n_misloc0']})")
    log.info(f"  acc_misloc1:        {tm['acc_misloc1']:.4f} (n={tm['n_misloc1']})")
    log.info(f"  cyto_nuc_f1_mean:   {tm['cyto_nuc_f1_mean']:.4f}")
    log.info(f"  nucleus_recall:     {tm['nucleus_recall']:.4f}")
    log.info(f"  nucleus_recall_m1:  {tm['nucleus_recall_m1']:.4f}")
    log.info("  per-class F1:")
    for n, v in tm["f1_per_class"].items():
        log.info(f"    {n:15s}: {v:.4f}")

    rep = classification_report(np.array(tm["labels"]), np.array(tm["preds"]),
                                labels=list(range(N_CLASSES)),
                                target_names=LOCATION_NAMES,
                                digits=4, zero_division=0)
    log.info("\nclassification_report:\n" + rep)

    test_summary = {k: tm[k] for k in [
        "balanced_accuracy", "accuracy", "f1_macro", "cyto_nuc_f1_mean",
        "acc_misloc0", "acc_misloc1", "nucleus_recall", "nucleus_recall_m1",
        "n_misloc0", "n_misloc1", "early_stop_metric", "f1_per_class",
        "confusion_matrix",
    ]}
    test_summary["class_names"] = LOCATION_NAMES
    test_summary["n_test"] = int(len(tm["labels"]))
    with open(out_dir / "test_results.json", "w") as f:
        json.dump(test_summary, f, indent=2)

    try:
        plot_confusion(tm["confusion_matrix"],
                       str(out_dir / "confusion_matrix_test.pdf"),
                       "V9 Test confusion matrix")
    except Exception as e:
        log.warning(f"Confusion plot failed: {e}")

    # Export
    export_predictions(base, rows, tokenizer,
                       batch_size=cfg.get("batch_size", 16),
                       max_length=cfg.get("max_length", 1022),
                       device=device,
                       out_csv=str(out_dir / "all_predictions.csv"))
    export_predictions(base, [r for r in rows if r["split"] == "test"], tokenizer,
                       batch_size=cfg.get("batch_size", 16),
                       max_length=cfg.get("max_length", 1022),
                       device=device,
                       out_csv=str(out_dir / "test_predictions_v9_only.csv"))

    log.info(f"All outputs saved under {out_dir}")
    log.info(
        "Note: this is V9 standalone test result. The two-stage cascade "
        "(V7→V9) test should be run via cascade_predict.py after this script."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpus",   default=None)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg, gpus=args.gpus)
