#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import argparse
import csv
import random
from pathlib import Path
from typing import Dict, List, Tuple

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def parse_nuc_filename(nuc_path: Path) -> Tuple[str, str]:
    """
    Robustly parse {protein_name}_{img_idx}_{nuc_id}_nuc.npy
    Allow protein_name to contain underscores by parsing from the right.

    Returns (img_idx, nuc_id)
    """
    name = nuc_path.name
    if not name.endswith("_nuc.npy"):
        raise ValueError(f"Not a nuc file: {name}")

    core = name[:-len("_nuc.npy")]  # remove suffix
    parts = core.split("_")
    if len(parts) < 3:
        raise ValueError(f"Unexpected nuc filename format: {name}")

    # last two tokens are img_idx and nuc_id
    img_idx = parts[-2]
    nuc_id = parts[-1]
    return img_idx, nuc_id


def collect_protein_samples(root: Path) -> Dict[str, List[Dict]]:
    """
    Scan root/{protein}/nuc, root/{protein}/pro, root/{protein}/{protein}_esm_embedding.npz
    Build per-protein sample rows.
    """
    proteins = sorted([p for p in root.iterdir() if p.is_dir()])
    protein_to_rows: Dict[str, List[Dict]] = {}

    for pdir in proteins:
        protein = pdir.name
        nuc_dir = pdir / "nuc"
        pro_dir = pdir / "pro"
        emb_file = pdir / f"{protein}_esm_650M_embedding.npz"

        if not nuc_dir.is_dir() or not pro_dir.is_dir() or not emb_file.is_file():
            # skip incomplete protein folder
            continue

        nuc_files = sorted(nuc_dir.glob(f"{protein}_*_nuc.npy"))
        rows = []

        for nf in nuc_files:
            try:
                img_idx, nuc_id = parse_nuc_filename(nf)
            except Exception:
                # skip weird files
                continue

            pf = pro_dir / f"{protein}_{img_idx}_{nuc_id}_pro.npy"
            if not pf.is_file():
                continue

            rows.append({
                "protein_name": protein,
                "img_idx": img_idx,
                "nuc_id": nuc_id,
                "nuc_file": str(nf),
                "pro_file": str(pf),
                "emb_file": str(emb_file),
                # split to be filled later
                "split": ""
            })

        if rows:
            protein_to_rows[protein] = rows

    return protein_to_rows


def greedy_split_by_ratio(
    protein_to_rows: Dict[str, List[Dict]],
    ratio_train: int,
    ratio_val: int,
    ratio_test: int,
    seed: int = 42,
    weight_protein: float = 0.5,
    weight_sample: float = 0.5,
) -> Dict[str, str]:
    """
    Assign each protein to a split such that:
      - protein-count ratio ~ n:m:k
      - sample-count ratio  ~ n:m:k

    Uses a greedy heuristic on a combined deficit score.
    """
    rng = random.Random(seed)

    proteins = list(protein_to_rows.keys())
    rng.shuffle(proteins)

    # stats per protein
    prot_counts = {p: len(protein_to_rows[p]) for p in proteins}

    total_proteins = len(proteins)
    total_samples = sum(prot_counts.values())

    # normalize ratios
    r_sum = ratio_train + ratio_val + ratio_test
    rt = ratio_train / r_sum
    rv = ratio_val / r_sum
    rtes = ratio_test / r_sum

    # target counts (rounded)
    target_p = {
        "train": round(total_proteins * rt),
        "val": round(total_proteins * rv),
        "test": round(total_proteins * rtes),
    }
    # fix rounding drift
    diff_p = total_proteins - sum(target_p.values())
    if diff_p != 0:
        # add/sub to train preferentially
        target_p["train"] += diff_p

    target_s = {
        "train": total_samples * rt,
        "val": total_samples * rv,
        "test": total_samples * rtes,
    }

    assigned_p = {"train": 0, "val": 0, "test": 0}
    assigned_s = {"train": 0, "val": 0, "test": 0}

    # sort proteins by sample size descending for better balancing
    proteins_sorted = sorted(proteins, key=lambda x: prot_counts[x], reverse=True)

    assignment: Dict[str, str] = {}

    def deficit_score(split: str) -> float:
        # protein deficit normalized
        tp = max(target_p[split], 1)
        ts = max(target_s[split], 1e-6)
        dp = (target_p[split] - assigned_p[split]) / tp
        ds = (target_s[split] - assigned_s[split]) / ts
        return weight_protein * dp + weight_sample * ds

    for protein in proteins_sorted:
        c = prot_counts[protein]

        # compute score if assign to each split
        best_split = None
        best_value = None

        for split in ("train", "val", "test"):
            # hard guard: avoid exceeding target protein count too much
            # allow small overflow for feasibility
            overflow = assigned_p[split] - target_p[split]
            if overflow >= 2:  # tolerate at most +1 protein over target early
                continue

            # simulate
            sim_p = assigned_p[split] + 1
            sim_s = assigned_s[split] + c

            # new deficits
            tp = max(target_p[split], 1)
            ts = max(target_s[split], 1e-6)
            dp = (target_p[split] - sim_p) / tp
            ds = (target_s[split] - sim_s) / ts

            score = weight_protein * dp + weight_sample * ds

            # choose the split that keeps deficit highest (i.e., most needs this protein)
            # In other words, prefer splits with larger remaining need.
            if best_value is None or score > best_value:
                best_value = score
                best_split = split

        # fallback: if all guarded out, pick the one with max deficit_score now
        if best_split is None:
            best_split = max(("train", "val", "test"), key=deficit_score)

        assignment[protein] = best_split
        assigned_p[best_split] += 1
        assigned_s[best_split] += c

    return assignment


def write_split_csv(
    out_csv: Path,
    protein_to_rows: Dict[str, List[Dict]],
    assignment: Dict[str, str],
):
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["protein_name", "img_idx", "nuc_id", "nuc_file", "pro_file", "emb_file", "split"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # stable order: by split then protein then img/nuc
        split_order = {"train": 0, "val": 1, "test": 2}
        proteins = sorted(protein_to_rows.keys(), key=lambda p: (split_order.get(assignment.get(p, "train"), 9), p))

        for protein in proteins:
            split = assignment.get(protein)
            if split is None:
                continue
            rows = protein_to_rows[protein]
            for r in rows:
                r["split"] = split
                writer.writerow({k: r.get(k, "") for k in fieldnames})


def print_stats(protein_to_rows: Dict[str, List[Dict]], assignment: Dict[str, str]):
    proteins = list(protein_to_rows.keys())
    total_proteins = len(proteins)
    total_samples = sum(len(protein_to_rows[p]) for p in proteins)

    split_proteins = {"train": [], "val": [], "test": []}
    split_samples = {"train": 0, "val": 0, "test": 0}

    for p in proteins:
        sp = assignment.get(p)
        if sp not in split_proteins:
            continue
        split_proteins[sp].append(p)
        split_samples[sp] += len(protein_to_rows[p])

    print("=" * 80)
    print(f"Total proteins: {total_proteins}")
    print(f"Total samples : {total_samples}")
    print("-" * 80)
    for sp in ("train", "val", "test"):
        print(
            f"{sp:5s} | proteins: {len(split_proteins[sp]):4d} "
            f"| samples: {split_samples[sp]:6d}"
        )
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description="Build DeepGPS_3D train/val/test split CSV by protein-level split."
    )
    parser.add_argument(
        "--output-root",
        default=os.path.join(_REPO_ROOT, "data", "process_data"),
        help="Root directory containing protein folders."
    )
    parser.add_argument(
        "--out-csv",
        default=os.path.join(_REPO_ROOT, "process_data", "split_csv", "train_val_split.csv"),
        help="Path to write split CSV."
    )

    # ========= Ratio hyperparameters: n:m:k =========
    # You can change these defaults directly, or pass them on the command line.
    parser.add_argument("--ratio-train", type=int, default=8, help="Train ratio (n)")
    parser.add_argument("--ratio-val", type=int, default=1, help="Val ratio (m)")
    parser.add_argument("--ratio-test", type=int, default=1, help="Test ratio (k)")
    # =================================================

    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Weights: balance both the "protein-count ratio" and the "sample-count ratio"
    parser.add_argument("--weight-protein", type=float, default=0.5, help="Weight for protein-count ratio")
    parser.add_argument("--weight-sample", type=float, default=0.5, help="Weight for sample-count ratio")

    args = parser.parse_args()

    root = Path(args.output_root).resolve()
    out_csv = Path(args.out_csv).resolve()

    if not root.exists():
        raise FileNotFoundError(f"Output root not found: {root}")

    protein_to_rows = collect_protein_samples(root)

    if not protein_to_rows:
        raise RuntimeError("No valid protein samples found. Check folder structure and filenames.")

    assignment = greedy_split_by_ratio(
        protein_to_rows=protein_to_rows,
        ratio_train=args.ratio_train,
        ratio_val=args.ratio_val,
        ratio_test=args.ratio_test,
        seed=args.seed,
        weight_protein=args.weight_protein,
        weight_sample=args.weight_sample,
    )

    write_split_csv(out_csv, protein_to_rows, assignment)
    print_stats(protein_to_rows, assignment)

    print(f"[DONE] CSV written to: {out_csv}")


if __name__ == "__main__":
    main()
