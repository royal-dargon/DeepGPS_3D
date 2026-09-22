"""
Dataset classes for ESM fine-tuning on protein mislocalization prediction.

Supports three modes:
  - "single"  : one sequence per sample (Scheme 1 baseline)
  - "pair"    : (WT, mutant) pairs (Scheme 2 Siamese)
  - "triplet" : (WT, normal_mut, misloc_mut) triplets (Scheme 4)
  - "multitask": single sequence + location label (Scheme 5)
"""

import csv
from collections import defaultdict
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

LABEL_MAP = {"normal": 0, "mut_misloc0": 1, "mut_misloc1": 2}

LOCATION_MAP = {
    "cytoplasm": 0, "ER": 1, "nucleus": 2, "mitochondria": 3,
    "plasma_membrane": 4, "Golgi": 5, "vesicles": 6,
    "Vesicles": 6, "cytoskeleton": 7,
}


def _load_csv(csv_path):
    rows = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def _build_wt_map(all_rows):
    """Build gene→WT sequence from ALL rows (reference rows may be in any split)."""
    wt_map = {}
    for r in all_rows:
        if r["Mutation"].strip() == "reference":
            wt_map[r["Gene"]] = r["Sequence"]
    return wt_map


class MislocDataset(Dataset):
    """Single-sequence dataset for classification (Scheme 1 / Scheme 5)."""

    def __init__(self, rows, tokenizer, max_length=1022, include_location=False):
        self.samples = rows
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_location = include_location

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        r = self.samples[idx]
        # No padding here; DataCollatorWithPadding pads to batch-max in the DataLoader
        enc = self.tokenizer(
            r["Sequence"],
            truncation=True,
            max_length=self.max_length,
            padding=False,          # dynamic padding handled by collator
            return_tensors=None,    # return plain lists for collator compatibility
        )
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": LABEL_MAP[r["Sequence_class"]],
        }
        if self.include_location:
            item["location"] = LOCATION_MAP.get(r["Primary_location"], 0)
        return item


class PairDataset(Dataset):
    """(WT, mutant) pair dataset for Siamese network (Scheme 2).

    wt_map is built from ALL rows so test/val mutants can find their WT
    even if the reference row is in the train split.
    """

    def __init__(self, rows, tokenizer, max_length=1022, wt_map=None):
        self.tokenizer = tokenizer
        self.max_length = max_length

        if wt_map is None:
            wt_map = {}
            for r in rows:
                if r["Mutation"].strip() == "reference":
                    wt_map[r["Gene"]] = r["Sequence"]

        self.pairs = []
        for r in rows:
            if r["Mutation"].strip() == "reference":
                continue
            gene = r["Gene"]
            if gene not in wt_map:
                continue
            is_misloc = 0 if r["Sequence_class"] == "normal" else 1
            self.pairs.append((wt_map[gene], r["Sequence"], is_misloc,
                                LABEL_MAP[r["Sequence_class"]]))

    def __len__(self):
        return len(self.pairs)

    def _enc(self, seq):
        return self.tokenizer(
            seq,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __getitem__(self, idx):
        wt_seq, mut_seq, is_misloc, label = self.pairs[idx]
        wt = self._enc(wt_seq)
        mt = self._enc(mut_seq)
        return {
            "wt_input_ids": wt["input_ids"].squeeze(0),
            "wt_attention_mask": wt["attention_mask"].squeeze(0),
            "mut_input_ids": mt["input_ids"].squeeze(0),
            "mut_attention_mask": mt["attention_mask"].squeeze(0),
            "is_misloc": is_misloc,
            "label": label,
        }


class TripletDataset(Dataset):
    """(anchor=WT, positive=normal_mut, negative=misloc_mut) triplets (Scheme 4).

    wt_map is built from ALL rows so test/val triplets can find their WT
    even if the reference row is in the train split.
    """

    def __init__(self, rows, tokenizer, max_length=1022, wt_map=None):
        self.tokenizer = tokenizer
        self.max_length = max_length

        gene_data = defaultdict(lambda: {"wt": None, "normal": [], "misloc": []})

        # Populate WT from wt_map if provided, else from rows
        if wt_map:
            for gene, seq in wt_map.items():
                gene_data[gene]["wt"] = seq

        for r in rows:
            g = r["Gene"]
            if r["Mutation"].strip() == "reference":
                if wt_map is None:
                    gene_data[g]["wt"] = r["Sequence"]
            elif r["Sequence_class"] == "normal":
                gene_data[g]["normal"].append(r["Sequence"])
            else:
                gene_data[g]["misloc"].append(r["Sequence"])

        self.triplets = []
        for g, d in gene_data.items():
            if d["wt"] is None or not d["normal"] or not d["misloc"]:
                continue
            for pos in d["normal"]:
                for neg in d["misloc"]:
                    self.triplets.append((d["wt"], pos, neg))

    def __len__(self):
        return len(self.triplets)

    def _enc(self, seq):
        return self.tokenizer(
            seq,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

    def __getitem__(self, idx):
        a, p, n = self.triplets[idx]
        ea, ep, en = self._enc(a), self._enc(p), self._enc(n)
        return {
            "a_input_ids": ea["input_ids"].squeeze(0),
            "a_attention_mask": ea["attention_mask"].squeeze(0),
            "p_input_ids": ep["input_ids"].squeeze(0),
            "p_attention_mask": ep["attention_mask"].squeeze(0),
            "n_input_ids": en["input_ids"].squeeze(0),
            "n_attention_mask": en["attention_mask"].squeeze(0),
        }


class DynamicPadCollator:
    """Pad input_ids / attention_mask to the batch-max length.

    Preserves key names (does NOT rename 'label' → 'labels' like HuggingFace's
    DataCollatorWithPadding does), and stacks all other integer fields as tensors.
    """

    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        batch = {
            "input_ids": [],
            "attention_mask": [],
        }
        other_keys = [k for k in features[0].keys()
                      if k not in ("input_ids", "attention_mask")]
        for k in other_keys:
            batch[k] = []

        for f in features:
            pad_len = max_len - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_token_id] * pad_len)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad_len)
            for k in other_keys:
                batch[k].append(f[k])

        return {
            "input_ids":      torch.tensor(batch["input_ids"],      dtype=torch.long),
            "attention_mask": torch.tensor(batch["attention_mask"], dtype=torch.long),
            **{k: torch.tensor(batch[k], dtype=torch.long) for k in other_keys},
        }


def build_loaders(csv_path, tokenizer, mode="single", batch_size=32,
                  max_length=1022, num_workers=4, include_location=False):
    """
    Returns train_loader, val_loader, test_loader for the given mode.
    mode: "single" | "pair" | "triplet" | "multitask"
    """
    all_rows = _load_csv(csv_path)
    # Build WT map from ALL rows so pair/triplet modes work across splits
    wt_map = _build_wt_map(all_rows)

    splits = {"train": [], "valid": [], "test": []}
    for r in all_rows:
        splits[r["split"]].append(r)

    def make_ds(split_rows):
        if mode in ("single", "multitask"):
            # NOTE: reference (WT) rows are the sole members of the 'normal' class
            # in this dataset — they MUST stay in training as class-0 samples.
            # The task is a 3-class problem: {WT, misloc0 mutant, misloc1 mutant}.
            return MislocDataset(split_rows, tokenizer, max_length,
                                 include_location=(mode == "multitask"))
        elif mode == "pair":
            return PairDataset(split_rows, tokenizer, max_length, wt_map=wt_map)
        elif mode == "triplet":
            return TripletDataset(split_rows, tokenizer, max_length, wt_map=wt_map)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    loaders = {}
    for split in ("train", "valid", "test"):
        ds = make_ds(splits[split])
        # Custom dynamic-padding collator; preserves 'label' key (unlike HF's
        # DataCollatorWithPadding which renames it to 'labels').
        # Only applicable to single/multitask modes; pair/triplet use fixed padding in _enc().
        collator = (DynamicPadCollator(pad_token_id=tokenizer.pad_token_id)
                    if mode in ("single", "multitask") else None)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=collator,
        )
    return loaders["train"], loaders["valid"], loaders["test"]


# ---------------------------------------------------------------------------
# WT-Mut Pair dataset for binary misloc0/misloc1 classification
# ---------------------------------------------------------------------------

class MislocPairDataset(Dataset):
    """
    Reads pre-built pair CSV produced by scripts/build_misloc_pair_dataset.py.

    Each sample returns raw sequences + metadata (tokenization is deferred to
    PairPadCollator so batch-level dynamic padding is possible).

    CSV columns: gene, variant, mutation, wt_sequence, mut_sequence,
                 label, split, primary_location
    """

    def __init__(self, csv_path):
        self.samples = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append({
                    "wt_sequence":      row["wt_sequence"],
                    "mut_sequence":     row["mut_sequence"],
                    "label":            int(row["label"]),
                    "gene":             row["gene"],
                    "mutation":         row["mutation"],
                    "variant":          row["variant"],
                    "primary_location": row["primary_location"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class PairPadCollator:
    """
    Collator for MislocPairDataset.

    Tokenizes wt_sequence and mut_sequence inside the collator so padding is
    done to batch-max length (dynamic padding), reducing wasted computation.
    Metadata fields (gene, mutation, variant, primary_location) are returned
    as lists of strings, NOT tensors.
    """

    def __init__(self, tokenizer, max_length=1022, pad_token_id=None):
        self.tokenizer   = tokenizer
        self.max_length  = max_length
        self.pad_id      = pad_token_id if pad_token_id is not None else tokenizer.pad_token_id

    def _tokenize_batch(self, seqs):
        """Tokenize a list of sequences and return padded tensors."""
        enc_list = [
            self.tokenizer(
                s,
                truncation=True,
                max_length=self.max_length,
                padding=False,
                return_tensors=None,
            )
            for s in seqs
        ]
        max_len = max(len(e["input_ids"]) for e in enc_list)
        input_ids      = []
        attention_mask = []
        for e in enc_list:
            pad_len = max_len - len(e["input_ids"])
            input_ids.append(e["input_ids"]      + [self.pad_id] * pad_len)
            attention_mask.append(e["attention_mask"] + [0]         * pad_len)
        return (
            torch.tensor(input_ids,      dtype=torch.long),
            torch.tensor(attention_mask, dtype=torch.long),
        )

    def __call__(self, features):
        wt_ids,  wt_mask  = self._tokenize_batch([f["wt_sequence"]  for f in features])
        mut_ids, mut_mask = self._tokenize_batch([f["mut_sequence"] for f in features])
        return {
            "wt_input_ids":       wt_ids,
            "wt_attention_mask":  wt_mask,
            "mut_input_ids":      mut_ids,
            "mut_attention_mask": mut_mask,
            "label": torch.tensor([f["label"] for f in features], dtype=torch.long),
            # metadata: keep as list of str for logging / result saving
            "gene":             [f["gene"]             for f in features],
            "mutation":         [f["mutation"]         for f in features],
            "variant":          [f["variant"]          for f in features],
            "primary_location": [f["primary_location"] for f in features],
        }


def build_pair_loaders(data_dir, tokenizer, batch_size=16, max_length=1022,
                       num_workers=4, oversample_train=False):
    """
    Build train / val / test DataLoaders from pre-built pair CSV files.

    Args:
        data_dir:        directory containing train_pairs.csv, valid_pairs.csv,
                         test_pairs.csv (output of build_misloc_pair_dataset.py)
        tokenizer:       ESM tokenizer
        batch_size:      per-GPU batch size
        max_length:      single-sequence max token length (truncation applied)
        num_workers:     DataLoader workers
        oversample_train: if True, use WeightedRandomSampler on the train split
                          so each class is drawn with equal probability per epoch,
                          mitigating the ~7:1 misloc0:misloc1 imbalance.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    data_dir = Path(data_dir)
    collator = PairPadCollator(tokenizer, max_length=max_length)
    loaders  = {}

    for split, fname in [("train", "train_pairs.csv"),
                         ("valid", "valid_pairs.csv"),
                         ("test",  "test_pairs.csv")]:
        ds = MislocPairDataset(data_dir / fname)

        if split == "train" and oversample_train:
            # Assign each sample a weight = 1 / class_count so both classes
            # are drawn at equal rates regardless of natural imbalance.
            labels      = [s["label"] for s in ds.samples]
            class_count = [labels.count(c) for c in (0, 1)]
            sample_w    = [1.0 / class_count[lbl] for lbl in labels]
            sampler = WeightedRandomSampler(
                weights     = sample_w,
                num_samples = len(sample_w),
                replacement = True,
            )
            loaders[split] = DataLoader(
                ds,
                batch_size  = batch_size,
                sampler     = sampler,       # mutually exclusive with shuffle=True
                num_workers = num_workers,
                pin_memory  = True,
                collate_fn  = collator,
            )
        else:
            loaders[split] = DataLoader(
                ds,
                batch_size  = batch_size,
                shuffle     = (split == "train"),
                num_workers = num_workers,
                pin_memory  = True,
                collate_fn  = collator,
            )

    return loaders["train"], loaders["valid"], loaders["test"]

