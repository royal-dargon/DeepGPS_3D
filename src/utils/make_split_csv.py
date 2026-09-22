#!/usr/bin/env python3
"""
Create a deterministic train/val split CSV by scanning processed data.
- Splits at the protein level to avoid leakage
- Writes a single CSV with a 'split' column: train/val
- Defaults read from src.config, can be overridden by CLI args

Usage examples:
  python -m src.utils.make_split_csv
  python -m src.utils.make_split_csv --train_ratio 0.85 --val_ratio 0.15
  python -m src.utils.make_split_csv --processed_data_path /path/to/output --output_csv results/split.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

from src.config import (
    PROCESSED_DATA_PATH as DEFAULT_DATA_ROOT,
    RESULTS_PATH as DEFAULT_RESULTS_ROOT,
    TRAIN_CONFIG,
    PROTEIN_NAMES_FILE,
)


@dataclass
class SampleRecord:
    protein_name: str
    img_idx: str
    nuc_id: str
    nuc_file: str
    pro_file: str
    emb_file: str
    split: str  # 'train' or 'val'


def list_proteins(processed_data_path: str, names_file: Optional[str]) -> List[str]:
    if names_file and os.path.isfile(names_file):
        with open(names_file, 'r', encoding='utf-8') as f:
            names = [ln.strip() for ln in f if ln.strip()]
    else:
        names = [
            d for d in os.listdir(processed_data_path)
            if os.path.isdir(os.path.join(processed_data_path, d))
        ]
    # Filter to only those with required dirs/files
    filtered: List[str] = []
    for name in names:
        base = os.path.join(processed_data_path, name)
        if os.path.isdir(os.path.join(base, 'nuc')) and os.path.isdir(os.path.join(base, 'pro')) and \
           os.path.isfile(os.path.join(base, f"{name}_esm_650M_embedding.npz")):
            filtered.append(name)
    return sorted(filtered)


def enumerate_samples_for_protein(processed_data_path: str, protein_name: str) -> List[Dict[str, str]]:
    protein_path = os.path.join(processed_data_path, protein_name)
    nuc_path = os.path.join(protein_path, 'nuc')
    pro_path = os.path.join(protein_path, 'pro')
    emb_path = os.path.join(protein_path, f"{protein_name}_esm_650M_embedding.npz")

    if not (os.path.isdir(nuc_path) and os.path.isdir(pro_path) and os.path.isfile(emb_path)):
        return []

    samples: List[Dict[str, str]] = []
    nuc_files = glob.glob(os.path.join(nuc_path, f"{protein_name}_*_nuc.npy"))
    for nuc_file in nuc_files:
        basename = os.path.basename(nuc_file)
        parts = basename.split("_")
        # expected: {protein_name}_{img_idx}_{nuc_id}_nuc.npy
        if len(parts) < 4:
            continue
        img_idx = parts[-3]
        nuc_id = parts[-2]
        pro_file = os.path.join(pro_path, f"{protein_name}_{img_idx}_{nuc_id}_pro.npy")
        if os.path.exists(pro_file):
            samples.append({
                'protein_name': protein_name,
                'img_idx': img_idx,
                'nuc_id': nuc_id,
                'nuc_file': nuc_file,
                'pro_file': pro_file,
                'emb_file': emb_path,
            })
    return samples


def split_by_protein(proteins: List[str], train_ratio: float, val_ratio: float, seed: int) -> Tuple[set, set]:
    assert 0.0 < train_ratio < 1.0 and 0.0 < val_ratio < 1.0 and train_ratio + val_ratio <= 1.0
    rng = random.Random(seed)
    ordered = list(proteins)
    rng.shuffle(ordered)
    n = len(ordered)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    # Ensure at least 1 sample if possible
    if n_train == 0 and n > 0:
        n_train = 1
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    train_set = set(ordered[:n_train])
    val_set = set(ordered[n_train:n_train + n_val])
    return train_set, val_set


def write_csv(output_csv: str, rows: List[SampleRecord]) -> None:
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    fieldnames = ['protein_name', 'img_idx', 'nuc_id', 'nuc_file', 'pro_file', 'emb_file', 'split']
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({
                'protein_name': r.protein_name,
                'img_idx': r.img_idx,
                'nuc_id': r.nuc_id,
                'nuc_file': r.nuc_file,
                'pro_file': r.pro_file,
                'emb_file': r.emb_file,
                'split': r.split,
            })


def main() -> None:
    # Read paths and ratios directly from config.py
    processed_data_path = DEFAULT_DATA_ROOT
    output_csv = os.path.join(DEFAULT_RESULTS_ROOT, 'train_val_split.csv')
    train_ratio = float(TRAIN_CONFIG['train_ratio'])
    val_ratio = float(TRAIN_CONFIG['val_ratio'])
    seed = int(TRAIN_CONFIG['seed'])
    names_file = PROTEIN_NAMES_FILE

    proteins = list_proteins(processed_data_path, names_file)
    train_set, val_set = split_by_protein(proteins, train_ratio, val_ratio, seed)

    records: List[SampleRecord] = []
    for p in proteins:
        split = 'train' if p in train_set else ('val' if p in val_set else 'ignore')
        if split == 'ignore':
            continue
        for s in enumerate_samples_for_protein(processed_data_path, p):
            records.append(SampleRecord(
                protein_name=s['protein_name'],
                img_idx=s['img_idx'],
                nuc_id=s['nuc_id'],
                nuc_file=s['nuc_file'],
                pro_file=s['pro_file'],
                emb_file=s['emb_file'],
                split=split,
            ))

    # Stable order
    records.sort(key=lambda r: (r.split, r.protein_name, r.img_idx, r.nuc_id))
    write_csv(output_csv, records)

    print(f"Wrote {len(records)} rows to {output_csv}")
    n_train = sum(1 for r in records if r.split == 'train')
    n_val = sum(1 for r in records if r.split == 'val')
    print(f"Samples - train: {n_train}, val: {n_val}")


if __name__ == '__main__':
    main()
