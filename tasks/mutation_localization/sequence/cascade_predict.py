#!/usr/bin/env python
"""
cascade_predict.py — Two-stage cascade inference: V7 binary → V9 conditional 8-class.

Pipeline:
  1) Stage A (V7): given (wt_seq, mut_seq, mut_pos, llr) → P(misloc1)
  2) Stage B (V9): given (mut_seq, wt_loc, mut_pos)       → 8-class P(mut_loc)
  3) Cascade decision:
       if P(misloc1) < threshold:    final_mut_loc = wt_loc        # direct copy
       else:                          final_mut_loc = V9.argmax()   # use V9

Outputs (per row):
  cascade_predictions.csv with columns:
    gene, variant, mutation, split, pair_type,
    wt_loc_name, gt_mut_loc_name,
    p_misloc1,                         # Stage A output
    v9_pred_mut_loc_name,              # Stage B argmax (always computed for transparency)
    final_mut_loc, final_mut_loc_name, # cascade decision
    decision_source,                   # 'wt_copy' or 'v9'
    prob_<class> × 8                   # V9 softmax probabilities

Usage:
  python cascade_predict.py \
      --v7_ckpt   outputs/misloc_binary/best_model.pt \
      --v9_ckpt   outputs/misloc_localization/best_model.pt \
      --pair_dir  data/mutation_localization \
      --llr_path  data/mutation_localization/llr_scores.csv \
      --out_dir   outputs/misloc_localization \
      --threshold 0.5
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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, accuracy_score,
    confusion_matrix, classification_report,
    roc_auc_score, average_precision_score,
)

_HERE = Path(__file__).parent
_ROOT = _HERE.parent.parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_ROOT))
from transformers import AutoModel, AutoTokenizer

from train_misloc_localization import (
    MutLocV9, parse_mutation, LOCATION_MAP, LOCATION_NAMES, N_CLASSES,
    CYTO_IDX, NUC_IDX,
)

logging.basicConfig(format="%(asctime)s | %(levelname)s | %(message)s",
                    datefmt="%H:%M:%S", level=logging.INFO)
log = logging.getLogger(__name__)


# ── V7 model definition (re-implemented locally to avoid reimport issues) ─────

class MutLocV7Binary(nn.Module):
    """Frozen ESM2 + V7 discriminator for binary misloc classification.

    Mirrors finetune_esm/outputs/twin_v7/train_v7.py (MutLocV7) without the
    diagnostic loc_head needed during training.
    """
    def __init__(self, model_path, hidden=1280, proj_dim=256,
                 site_dim=128, llr_dim=16, dropout=0.4):
        super().__init__()
        log.info("Loading ESM2 (frozen) for V7...")
        self.esm = AutoModel.from_pretrained(str(model_path))
        for p in self.esm.parameters():
            p.requires_grad = False
        self.esm.eval()

        self.seq_proj = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.site_mlp = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, site_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.llr_enc = nn.Sequential(nn.Linear(1, llr_dim), nn.GELU())
        disc_in = 2 * proj_dim + site_dim + llr_dim
        self.discriminator = nn.Sequential(
            nn.LayerNorm(disc_in),
            nn.Linear(disc_in, 128),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.misloc_head = nn.Linear(128, 1)
        # diagnostic head present in V7 ckpt (required for state_dict compatibility)
        self.loc_head = nn.Linear(proj_dim, 8)

    def _mean_pool(self, h, mask):
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1e-8)

    @torch.no_grad()
    def _encode(self, ids, mask):
        self.esm.eval()
        out = self.esm(input_ids=ids, attention_mask=mask)
        return self._mean_pool(out.last_hidden_state, mask), out.last_hidden_state

    def forward(self, wt_ids, wt_mask, mut_ids, mut_mask, mut_pos, has_site, llr):
        h_wt,  res_wt  = self._encode(wt_ids,  wt_mask)
        h_mut, res_mut = self._encode(mut_ids, mut_mask)

        h_wt_p  = self.seq_proj(h_wt)
        h_mut_p = self.seq_proj(h_mut)
        delta_p     = h_mut_p - h_wt_p
        abs_delta_p = delta_p.abs()

        B = wt_ids.shape[0]
        T = res_wt.shape[1]
        token_pos = (mut_pos + 1).clamp(0, T - 1)
        idx = torch.arange(B, device=wt_ids.device)
        delta_site_raw = (res_mut[idx, token_pos] - res_wt[idx, token_pos]).abs()
        if has_site is not None:
            delta_site_raw = delta_site_raw * has_site.float().unsqueeze(-1)
        e_site = self.site_mlp(delta_site_raw)
        e_llr  = self.llr_enc(llr.float().view(B, 1))

        disc_in = torch.cat([delta_p, abs_delta_p, e_site, e_llr], dim=-1)
        h = self.discriminator(disc_in)
        return self.misloc_head(h).squeeze(-1)   # [B] logit


# ── Data: pairs with both wt and mut info (mirrors V7 + V9 needs) ─────────────

def load_llr_map(llr_path):
    if llr_path is None or not Path(llr_path).exists():
        return {}
    out = {}
    with open(llr_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("parseable", "True") == "True":
                try:
                    out[(r["gene"], r["variant"])] = float(r["llr"])
                except ValueError:
                    continue
    log.info(f"Loaded {len(out)} LLR scores from {llr_path}")
    return out


def load_pair_rows(pair_dir, llr_path=None, splits=("train", "valid", "test")):
    pair_dir = Path(pair_dir)
    llr_map = load_llr_map(llr_path)
    rows = []
    for split in splits:
        fp = pair_dir / f"{split}_pairs.csv"
        if not fp.exists():
            log.warning(f"Missing {fp}")
            continue
        with open(fp, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r.get("pair_type", "") != "ref_mut":
                    continue
                wt_seq  = r["wt_sequence"].strip()
                mut_seq = r["mut_sequence"].strip()
                if not wt_seq or not mut_seq:
                    continue
                wt_loc  = LOCATION_MAP.get(r.get("wt_primary_location", ""), -1)
                mut_loc = LOCATION_MAP.get(r.get("mut_primary_location", ""), -1)
                if wt_loc < 0 or mut_loc < 0:
                    continue
                parsed = parse_mutation(r["mutation"].strip())
                mut_pos = parsed[1] if parsed is not None else -1
                llr = llr_map.get((r["gene"], r["variant"]), 0.0)
                rows.append({
                    "wt_seq":   wt_seq,
                    "mut_seq":  mut_seq,
                    "wt_loc":   wt_loc,
                    "mut_loc":  mut_loc,
                    "mut_pos":  mut_pos,
                    "llr":      llr,
                    "gene":     r["gene"],
                    "variant":  r["variant"],
                    "mutation": r["mutation"].strip(),
                    "pair_type": r.get("pair_type", "ref_mut"),
                    "split":    split,
                })
    return rows


class PairDataset(Dataset):
    def __init__(self, rows): self.rows = rows
    def __len__(self):        return len(self.rows)
    def __getitem__(self, i): return self.rows[i]


class PairCollator:
    def __init__(self, tokenizer, max_length=1022):
        self.tok = tokenizer
        self.max_length = max_length
        self.pad_id = tokenizer.pad_token_id

    def _tokenize(self, seqs):
        enc = [
            self.tok(s, truncation=True, max_length=self.max_length,
                     padding=False, return_tensors=None)
            for s in seqs
        ]
        max_len = max(len(e["input_ids"]) for e in enc)
        ids, masks = [], []
        for e in enc:
            pad = max_len - len(e["input_ids"])
            ids.append(e["input_ids"] + [self.pad_id] * pad)
            masks.append(e["attention_mask"] + [0] * pad)
        return torch.tensor(ids, dtype=torch.long), torch.tensor(masks, dtype=torch.long)

    def __call__(self, features):
        wt_ids,  wt_mask  = self._tokenize([f["wt_seq"]  for f in features])
        mut_ids, mut_mask = self._tokenize([f["mut_seq"] for f in features])
        return {
            "wt_input_ids": wt_ids,   "wt_attention_mask": wt_mask,
            "mut_input_ids": mut_ids, "mut_attention_mask": mut_mask,
            "wt_loc":   torch.tensor([f["wt_loc"]   for f in features], dtype=torch.long),
            "mut_loc":  torch.tensor([f["mut_loc"]  for f in features], dtype=torch.long),
            "mut_pos":  torch.tensor([f["mut_pos"]  for f in features], dtype=torch.long),
            "llr":      torch.tensor([f["llr"]      for f in features], dtype=torch.float),
            "gene":     [f["gene"]     for f in features],
            "variant":  [f["variant"]  for f in features],
            "mutation": [f["mutation"] for f in features],
            "split":    [f["split"]    for f in features],
            "pair_type": [f["pair_type"] for f in features],
        }


# ── Cascade ───────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_cascade(v7, v9, loader, device, threshold=0.5, smart_tau=0.65):
    """Run two cascade variants jointly; both written to output rows.

    Hard cascade (V7 → V9):
      if p_misloc1 < threshold: final = wt_loc
      else:                      final = V9.argmax

    Smart cascade (V9 confidence only, doesn't depend on V7):
      if V9.argmax == wt_loc:         smart_final = wt_loc        # V9 chose copy
      elif V9.max_prob >= smart_tau:  smart_final = V9.argmax     # V9 high-conf jump
      else:                            smart_final = wt_loc        # default safe

    Empirically (test), smart cascade > hard cascade > baseline
    on misloc1 detection while preserving misloc0 accuracy.
    """
    v7.eval(); v9.eval()
    out_rows = []
    p_m1_all, gt_m1_all = [], []          # for AUROC of Stage A
    for batch in tqdm(loader, desc="Cascade infer", ncols=115, leave=False):
        wt_ids   = batch["wt_input_ids"].to(device)
        wt_mask  = batch["wt_attention_mask"].to(device)
        mut_ids  = batch["mut_input_ids"].to(device)
        mut_mask = batch["mut_attention_mask"].to(device)
        wt_loc   = batch["wt_loc"].to(device)
        mut_loc  = batch["mut_loc"].to(device)
        mp_raw   = batch["mut_pos"].to(device)
        llr      = batch["llr"].to(device)
        has_site = (mp_raw >= 0)
        mp = mp_raw.clamp(min=0)

        # Stage A: V7 binary
        v7_logit = v7(wt_ids, wt_mask, mut_ids, mut_mask, mp, has_site, llr)
        p_m1 = torch.sigmoid(v7_logit)               # [B]

        # Stage B: V9 conditional 8-class (always run, for transparency)
        v9_logits, _ = v9(mut_ids, mut_mask, wt_loc, mp, has_site)
        v9_probs = F.softmax(v9_logits, dim=-1)       # [B, 8]
        v9_preds = v9_probs.argmax(-1)                 # [B]
        v9_max_p = v9_probs.max(-1).values              # [B]

        # Hard cascade decision (V7-driven)
        use_v9 = p_m1 >= threshold                    # [B] bool
        final = torch.where(use_v9, v9_preds, wt_loc)  # [B]

        # Smart cascade decision (V9-confidence-driven, ignores V7)
        v9_says_copy = (v9_preds == wt_loc)
        v9_confident_jump = (~v9_says_copy) & (v9_max_p >= smart_tau)
        smart_final = torch.where(v9_says_copy, wt_loc,
                       torch.where(v9_confident_jump, v9_preds, wt_loc))

        for i in range(wt_ids.shape[0]):
            out_rows.append({
                "gene":      batch["gene"][i],
                "variant":   batch["variant"][i],
                "mutation":  batch["mutation"][i],
                "split":     batch["split"][i],
                "pair_type": batch["pair_type"][i],
                "wt_loc":    int(wt_loc[i]),
                "wt_loc_name": LOCATION_NAMES[int(wt_loc[i])],
                "gt_mut_loc": int(mut_loc[i]),
                "gt_mut_loc_name": LOCATION_NAMES[int(mut_loc[i])],
                "p_misloc1": float(p_m1[i]),
                "v9_pred_mut_loc": int(v9_preds[i]),
                "v9_pred_mut_loc_name": LOCATION_NAMES[int(v9_preds[i])],
                "v9_max_prob": float(v9_max_p[i]),
                "final_mut_loc": int(final[i]),
                "final_mut_loc_name": LOCATION_NAMES[int(final[i])],
                "decision_source": "v9" if bool(use_v9[i]) else "wt_copy",
                "smart_final_mut_loc": int(smart_final[i]),
                "smart_final_mut_loc_name": LOCATION_NAMES[int(smart_final[i])],
                "smart_decision_source": (
                    "v9_copy" if bool(v9_says_copy[i])
                    else ("v9_jump" if bool(v9_confident_jump[i])
                          else "wt_default")
                ),
                **{f"prob_{LOCATION_NAMES[c]}": float(v9_probs[i, c]) for c in range(N_CLASSES)},
            })
            p_m1_all.append(float(p_m1[i]))
            gt_m1_all.append(int(int(mut_loc[i]) != int(wt_loc[i])))

    return out_rows, np.array(p_m1_all), np.array(gt_m1_all)


def evaluate_split(rows, split, pred_col="final_mut_loc"):
    sp = [r for r in rows if r["split"] == split]
    if not sp:
        return None
    gt = np.array([r["gt_mut_loc"] for r in sp])
    pr = np.array([r[pred_col]    for r in sp])
    wt = np.array([r["wt_loc"]    for r in sp])
    is_m1 = (gt != wt)

    res = {
        "split":              split,
        "pred_col":           pred_col,
        "n":                  int(len(sp)),
        "n_misloc0":          int((~is_m1).sum()),
        "n_misloc1":          int(is_m1.sum()),
        "balanced_accuracy":  float(balanced_accuracy_score(gt, pr)),
        "accuracy":           float(accuracy_score(gt, pr)),
        "f1_macro":           float(f1_score(gt, pr, average="macro",
                                              labels=list(range(N_CLASSES)),
                                              zero_division=0)),
        "acc_misloc0":        float((pr[~is_m1] == gt[~is_m1]).mean()) if (~is_m1).any() else 0.0,
        "acc_misloc1":        float((pr[is_m1]  == gt[is_m1]).mean())  if is_m1.any() else 0.0,
        "nucleus_recall":     float(((pr == NUC_IDX) & (gt == NUC_IDX)).sum()
                                    / max((gt == NUC_IDX).sum(), 1)),
        "nucleus_recall_m1":  (
            float(((pr[is_m1] == NUC_IDX) & (gt[is_m1] == NUC_IDX)).sum()
                  / max((gt[is_m1] == NUC_IDX).sum(), 1))
            if is_m1.any() else 0.0
        ),
        "f1_per_class":       {LOCATION_NAMES[i]: float(f1_score(
            gt, pr, average=None, labels=list(range(N_CLASSES)),
            zero_division=0)[i]) for i in range(N_CLASSES)},
        "confusion_matrix":   confusion_matrix(gt, pr, labels=list(range(N_CLASSES))).tolist(),
    }
    if pred_col == "final_mut_loc":
        res["decision_breakdown"] = {
            "wt_copy_count":   int(sum(1 for r in sp if r["decision_source"] == "wt_copy")),
            "v9_count":        int(sum(1 for r in sp if r["decision_source"] == "v9")),
        }
    elif pred_col == "smart_final_mut_loc":
        res["decision_breakdown"] = {
            "v9_copy":     int(sum(1 for r in sp if r["smart_decision_source"] == "v9_copy")),
            "v9_jump":     int(sum(1 for r in sp if r["smart_decision_source"] == "v9_jump")),
            "wt_default":  int(sum(1 for r in sp if r["smart_decision_source"] == "wt_default")),
        }
    return res


def evaluate_stageA(p_m1, gt_m1):
    """Stage A binary metrics (gt_m1 = 1 if mut_loc != wt_loc)."""
    if len(p_m1) == 0:
        return {}
    pred = (p_m1 >= 0.5).astype(int)
    cm = confusion_matrix(gt_m1, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = float(tp / max(tp + fn, 1))
    spec = float(tn / max(tn + fp, 1))
    res = {
        "n":            int(len(p_m1)),
        "n_pos":        int(gt_m1.sum()),
        "n_neg":        int((1 - gt_m1).sum()),
        "auroc":        float(roc_auc_score(gt_m1, p_m1)) if gt_m1.sum() > 0 and gt_m1.sum() < len(gt_m1) else None,
        "auprc":        float(average_precision_score(gt_m1, p_m1)) if gt_m1.sum() > 0 else None,
        "sensitivity":  sens,
        "specificity":  spec,
        "confusion_matrix_at_0.5": cm.tolist(),
    }
    return res


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v7_ckpt",   required=True)
    parser.add_argument("--v9_ckpt",   required=True)
    parser.add_argument("--pair_dir",  required=True)
    parser.add_argument("--model_path", required=True,
                        help="ESM2 directory (used by both V7 and V9)")
    parser.add_argument("--llr_path",  default=None)
    parser.add_argument("--out_dir",   required=True)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="V7 threshold; if p_misloc1 ≥ τ → use V9, else copy wt_loc")
    parser.add_argument("--smart_tau", type=float, default=0.65,
                        help="V9-confidence threshold for smart cascade (jump vs default)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=1022)
    parser.add_argument("--gpus",       default=None)
    parser.add_argument("--splits",     default="train,valid,test")
    args = parser.parse_args()

    if args.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Device: {device}")
    log.info(f"Cascade threshold τ = {args.threshold}")

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())

    # ── Build models ─────────────────────────────────────────────────────
    v7 = MutLocV7Binary(model_path=args.model_path).to(device)
    v7_sd = torch.load(args.v7_ckpt, map_location=device, weights_only=False)
    v7.load_state_dict(v7_sd, strict=False)
    log.info(f"Loaded V7 (Stage A) from {args.v7_ckpt}")

    v9 = MutLocV9(
        model_path=args.model_path,
        hidden=1280, wt_loc_dim=64,
        head_dims=(768, 384), n_classes=N_CLASSES,
        dropout=0.4, site_pool_init_sigma=20.0,
    ).to(device)
    v9_ckpt = torch.load(args.v9_ckpt, map_location=device, weights_only=False)
    v9.load_state_dict(v9_ckpt["model"], strict=False)
    log.info(f"Loaded V9 (Stage B) from {args.v9_ckpt}")

    # ── Data ──────────────────────────────────────────────────────────────
    rows = load_pair_rows(args.pair_dir, llr_path=args.llr_path, splits=splits)
    log.info(f"Loaded {len(rows)} ref_mut rows over splits {splits}")
    by_split = Counter(r["split"] for r in rows)
    log.info(f"  by split: {dict(by_split)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    collator = PairCollator(tokenizer, max_length=args.max_length)
    dl = DataLoader(PairDataset(rows), batch_size=args.batch_size,
                    shuffle=False, num_workers=2, pin_memory=True, collate_fn=collator)

    # ── Run cascade ──────────────────────────────────────────────────────
    out_rows, p_m1, gt_m1 = run_cascade(v7, v9, dl, device,
                                        threshold=args.threshold,
                                        smart_tau=args.smart_tau)
    log.info(f"Total predictions: {len(out_rows)}")

    # Save CSV
    csv_path = out_dir / "cascade_predictions.csv"
    fieldnames = list(out_rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in out_rows:
            w.writerow(r)
    log.info(f"Saved {csv_path}")

    # Also a test-only convenience CSV (for downstream inference_testset.py)
    test_csv = out_dir / "cascade_test_predictions.csv"
    test_only = [r for r in out_rows if r["split"] == "test"]
    if test_only:
        with open(test_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in test_only:
                w.writerow(r)
        log.info(f"Saved {test_csv} (test-only, n={len(test_only)})")

    # ── Per-split metrics for BOTH cascade variants ──────────────────────
    summary = {
        "threshold": args.threshold,
        "smart_tau": args.smart_tau,
        "splits_hard":  {},   # V7-driven cascade
        "splits_smart": {},   # V9-confidence-driven cascade
    }
    for split in splits:
        m_hard  = evaluate_split(out_rows, split, pred_col="final_mut_loc")
        m_smart = evaluate_split(out_rows, split, pred_col="smart_final_mut_loc")
        if m_hard is None and m_smart is None:
            continue
        summary["splits_hard"][split]  = m_hard
        summary["splits_smart"][split] = m_smart
        log.info(
            f"\n=== HARD cascade [{split}] (n={m_hard['n']}, m0={m_hard['n_misloc0']}, m1={m_hard['n_misloc1']}) ==="
        )
        log.info(f"  balanced_accuracy:  {m_hard['balanced_accuracy']:.4f}  accuracy: {m_hard['accuracy']:.4f}")
        log.info(f"  acc_misloc0: {m_hard['acc_misloc0']:.4f}  acc_misloc1: {m_hard['acc_misloc1']:.4f}")
        log.info(f"  nucleus_recall: {m_hard['nucleus_recall']:.4f}  nucleus_recall_m1: {m_hard['nucleus_recall_m1']:.4f}")
        log.info(f"  decision: {m_hard['decision_breakdown']}")

        log.info(
            f"\n=== SMART cascade [{split}] τ_jump={args.smart_tau} ==="
        )
        log.info(f"  balanced_accuracy:  {m_smart['balanced_accuracy']:.4f}  accuracy: {m_smart['accuracy']:.4f}")
        log.info(f"  acc_misloc0: {m_smart['acc_misloc0']:.4f}  acc_misloc1: {m_smart['acc_misloc1']:.4f}")
        log.info(f"  nucleus_recall: {m_smart['nucleus_recall']:.4f}  nucleus_recall_m1: {m_smart['nucleus_recall_m1']:.4f}")
        log.info(f"  decision: {m_smart['decision_breakdown']}")

    # Stage A standalone metrics on test split (for diagnostic)
    test_idx = np.array([i for i, r in enumerate(out_rows) if r["split"] == "test"])
    if len(test_idx) > 0:
        sa = evaluate_stageA(p_m1[test_idx], gt_m1[test_idx])
        summary["stageA_test"] = sa
        log.info(
            f"\n=== Stage A (V7) standalone on test ===\n"
            f"  AUROC={sa.get('auroc')}  AUPRC={sa.get('auprc')}\n"
            f"  sensitivity={sa.get('sensitivity'):.4f}  specificity={sa.get('specificity'):.4f}\n"
            f"  cm@0.5: {sa.get('confusion_matrix_at_0.5')}"
        )

    with open(out_dir / "cascade_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    log.info(f"Summary -> {out_dir / 'cascade_summary.json'}")


if __name__ == "__main__":
    main()
