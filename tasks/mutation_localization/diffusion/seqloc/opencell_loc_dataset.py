"""
opencell_loc_dataset.py — V2 dataset: WT-only OpenCell samples with loc labels.

Unlike V1's CrossProteinDataset, this dataset returns clean (seq_emb, real_loc, image)
triples with NO cross-protein pairing. seq_emb and loc_label are always consistent.

Each sample:
    {
      "nuclei":   [1, D, H, W]   (the cell's nuclei volume)
      "protein":  [1, D, H, W]   (the protein image, to be denoised)
      "seq_emb":  [1280]         (ESM2 mean-pool embedding)
      "loc_label": int 0-7       (from loc_labels_csv)
      "gene":     str
    }

Data sources:
  data_root         : per-gene processed dir with nuc/, pro/, embedding npz
  loc_labels_csv    : gene -> loc_class (built by scripts/build_opencell_loc_labels.py)
"""

import csv
import os
import glob
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

from .seqloc_conditioner import LOCATION_MAP


class OpenCellLocDataset(Dataset):
    """WT-only protein samples with loc labels."""

    def __init__(self, data_root, loc_labels_csv, target_size=(64, 144, 144)):
        self.data_root = Path(data_root)
        self.target_size = tuple(target_size)

        # Load loc labels: gene -> int (column names: gene, loc_class, loc_name)
        self.gene_to_loc = {}
        with open(loc_labels_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                gene = r.get("gene") or r.get("protein_name")
                # Try numeric loc_class first; fall back to loc_name lookup
                cls_str = r.get("loc_class", "")
                if cls_str and cls_str.lstrip("-").isdigit():
                    li = int(cls_str)
                else:
                    name = r.get("loc_name") or r.get("primary_location") or r.get("loc_label", "")
                    li = LOCATION_MAP.get(name, -1)
                if not gene or li < 0 or li >= 8:
                    continue
                self.gene_to_loc[gene] = li
        print(f"[OpenCellLocDataset] Loaded {len(self.gene_to_loc)} labeled genes")

        # Discover samples (only for genes with labels and embedding)
        self.samples = []
        for gene, loc in self.gene_to_loc.items():
            gene_dir = self.data_root / gene
            if not gene_dir.is_dir():
                continue
            emb_f = gene_dir / f"{gene}_esm_650M_embedding.npz"
            if not emb_f.exists():
                continue
            nuc_dir = gene_dir / "nuc"
            pro_dir = gene_dir / "pro"
            if not (nuc_dir.is_dir() and pro_dir.is_dir()):
                continue
            for nuc_f in glob.glob(str(nuc_dir / f"{gene}_*_nuc.npy")):
                base = os.path.basename(nuc_f)
                parts = base.split("_")
                if len(parts) < 3:
                    continue
                img_idx = parts[-3]; nuc_id = parts[-2]
                pro_f = pro_dir / f"{gene}_{img_idx}_{nuc_id}_pro.npy"
                if pro_f.exists():
                    self.samples.append({
                        "gene":     gene,
                        "loc":      loc,
                        "img_idx":  img_idx,
                        "nuc_id":   nuc_id,
                        "nuc_file": nuc_f,
                        "pro_file": str(pro_f),
                        "emb_file": str(emb_f),
                    })
        print(f"[OpenCellLocDataset] {len(self.samples)} samples across "
              f"{len(set(s['gene'] for s in self.samples))} genes")

        # Class distribution
        from collections import Counter
        cnt = Counter(s["loc"] for s in self.samples)
        for c in sorted(cnt):
            print(f"  loc={c}: {cnt[c]} samples")

    def __len__(self):
        return len(self.samples)

    def _normalize(self, arr):
        mn, mx = arr.min(), arr.max()
        if mx > mn:
            return (arr - mn) / (mx - mn)
        return arr

    def _resize(self, arr):
        if arr.shape == self.target_size:
            return arr
        from scipy.ndimage import zoom
        factors = [t / s for t, s in zip(self.target_size, arr.shape)]
        return zoom(arr, factors, order=1)

    def __getitem__(self, idx):
        s = self.samples[idx]
        nuc = np.load(s["nuc_file"]).astype(np.float32)
        pro = np.load(s["pro_file"]).astype(np.float32)
        nuc = self._normalize(self._resize(nuc))
        pro = self._normalize(self._resize(pro))

        emb = np.load(s["emb_file"])["embedding"].astype(np.float32)

        return {
            "nuclei":    torch.from_numpy(nuc).unsqueeze(0),
            "protein":   torch.from_numpy(pro).unsqueeze(0),
            "seq_emb":   torch.from_numpy(emb),
            "loc_label": torch.tensor(s["loc"], dtype=torch.long),
            "gene":      s["gene"],
        }


def gene_split(dataset: OpenCellLocDataset, train_gene_ratio=0.85, seed=42):
    """Gene-level split (no leakage). Returns (train_idx, val_idx)."""
    import random
    genes = sorted(set(s["gene"] for s in dataset.samples))
    rng = random.Random(seed); rng.shuffle(genes)
    n_train = int(len(genes) * train_gene_ratio)
    train_genes = set(genes[:n_train])
    val_genes   = set(genes[n_train:])
    train_idx = [i for i, s in enumerate(dataset.samples) if s["gene"] in train_genes]
    val_idx   = [i for i, s in enumerate(dataset.samples) if s["gene"] in val_genes]
    return train_idx, val_idx
