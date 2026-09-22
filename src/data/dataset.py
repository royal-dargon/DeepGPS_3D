"""
Dataset module for loading and processing DeepGPS-3D data (minimal version).
"""
import os
import glob
import csv
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Tuple, Optional

from src.config import TARGET_SIZE, RESULTS_PATH

# Filename of the precomputed ESM2 embedding stored per protein.
ESM_EMBEDDING_FILENAME = "{protein_name}_esm_650M_embedding.npz"


class ProteinDataset(Dataset):
    """
    Protein/nucleus dataset (minimal): loads the nuclear 3D volume and the
    protein 3D volume.

    Expected directory structure:
    - {protein_name}/
      - nuc/
        - {protein_name}_{img_idx}_{nuc_id}_nuc.npy
      - pro/
        - {protein_name}_{img_idx}_{nuc_id}_pro.npy
      - {protein_name}_esm_650M_embedding.npz
    """

    def __init__(
        self,
        processed_data_path: str,
        protein_list: Optional[List[str]] = None,
        transform=None,
        split_csv: Optional[str] = None,
        split: Optional[str] = None,
    ):
        self.processed_data_path = processed_data_path
        self.transform = transform

        # If a CSV split is provided and exists, build samples from the CSV with
        # an optional split filter.
        if split_csv is not None and os.path.isfile(split_csv):
            self.protein_list = protein_list  # may be None
            self.samples = []
            with open(split_csv, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if split is not None and row.get('split') != split:
                        continue
                    pname = row.get('protein_name')
                    if self.protein_list is not None and pname not in self.protein_list:
                        continue
                    nuc_file = row.get('nuc_file'); pro_file = row.get('pro_file'); emb_file = row.get('emb_file')
                    if not (nuc_file and pro_file and emb_file):
                        continue
                    if not (os.path.isfile(nuc_file) and os.path.isfile(pro_file) and os.path.isfile(emb_file)):
                        continue
                    self.samples.append({
                        "protein_name": pname,
                        "img_idx": row.get('img_idx', ''),
                        "nuc_id": row.get('nuc_id', ''),
                        "nuc_file": nuc_file,
                        "pro_file": pro_file,
                        "emb_file": emb_file,
                    })
        else:
            # Fall back to a directory scan (original behavior)
            if protein_list is None:
                protein_list = [
                    d for d in os.listdir(processed_data_path)
                    if os.path.isdir(os.path.join(processed_data_path, d)) and
                    os.path.exists(os.path.join(processed_data_path, d, "nuc"))
                ]

            self.protein_list = protein_list
            self.samples = []

            for protein_name in self.protein_list:
                protein_path = os.path.join(processed_data_path, protein_name)
                nuc_path = os.path.join(protein_path, "nuc")
                pro_path = os.path.join(protein_path, "pro")
                emb_path = os.path.join(
                    protein_path, ESM_EMBEDDING_FILENAME.format(protein_name=protein_name)
                )

                if not (os.path.exists(nuc_path) and os.path.exists(pro_path) and os.path.isfile(emb_path)):
                    continue

                nuc_files = glob.glob(os.path.join(nuc_path, f"{protein_name}_*_nuc.npy"))

                for nuc_file in nuc_files:
                    basename = os.path.basename(nuc_file)
                    parts = basename.split("_")
                    if len(parts) < 3:
                        continue

                    img_idx = parts[-3]
                    nuc_id = parts[-2]

                    pro_file = os.path.join(pro_path, f"{protein_name}_{img_idx}_{nuc_id}_pro.npy")

                    if os.path.exists(pro_file):
                        self.samples.append({
                            "protein_name": protein_name,
                            "img_idx": img_idx,
                            "nuc_id": nuc_id,
                            "nuc_file": nuc_file,
                            "pro_file": pro_file,
                            "emb_file": emb_path,
                        })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        nuc_data = np.load(sample["nuc_file"]).astype(np.float32)
        pro_data = np.load(sample["pro_file"]).astype(np.float32)

        if nuc_data.shape != TARGET_SIZE:
            nuc_data = self._resize_data(nuc_data, TARGET_SIZE)
        if pro_data.shape != TARGET_SIZE:
            pro_data = self._resize_data(pro_data, TARGET_SIZE)

        nuc_data = self._normalize_data(nuc_data)
        pro_data = self._normalize_data(pro_data)

        nuc_tensor = torch.from_numpy(nuc_data).unsqueeze(0)
        pro_tensor = torch.from_numpy(pro_data).unsqueeze(0)

        if self.transform:
            nuc_tensor = self.transform(nuc_tensor)
            pro_tensor = self.transform(pro_tensor)

        # Load the precomputed sequence embedding (existence is filtered in __init__).
        emb_npz = np.load(sample["emb_file"])
        seq_emb = torch.from_numpy(emb_npz["embedding"].astype(np.float32))

        return {
            "protein_name": sample["protein_name"],
            "nuclei": nuc_tensor,
            "protein": pro_tensor,
            "seq_emb": seq_emb,
        }

    def _normalize_data(self, data: np.ndarray) -> np.ndarray:
        min_val = data.min()
        max_val = data.max()
        if max_val > min_val:
            return (data - min_val) / (max_val - min_val)
        return data

    def _resize_data(self, data: np.ndarray, target_size: Tuple[int, int, int]) -> np.ndarray:
        from scipy.ndimage import zoom
        factors = [t / s for t, s in zip(target_size, data.shape)]
        return zoom(data, factors, order=1)


def get_dataloader(
    processed_data_path: str,
    batch_size: int = 8,
    protein_list: Optional[List[str]] = None,
    shuffle: bool = True,
    num_workers: int = 4,
    split_csv: Optional[str] = None,
    split: Optional[str] = None,
) -> DataLoader:
    dataset = ProteinDataset(
        processed_data_path=processed_data_path,
        protein_list=protein_list,
        split_csv=split_csv,
        split=split,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True
    )

    return dataloader


def split_dataset(
    processed_data_path: str,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    # Prefer a CSV split if present
    split_csv_path = os.path.join(RESULTS_PATH, 'train_val_split.csv')
    if os.path.isfile(split_csv_path):
        print(f'Using CSV split at {split_csv_path}')
        train_loader = get_dataloader(
            processed_data_path=processed_data_path,
            protein_list=None,
            shuffle=True,
            split_csv=split_csv_path,
            split='train',
        )
        val_loader = get_dataloader(
            processed_data_path=processed_data_path,
            protein_list=None,
            shuffle=False,
            split_csv=split_csv_path,
            split='val',
        )
        # No explicit test split in the CSV; returns an empty loader if 'test' is absent.
        test_loader = get_dataloader(
            processed_data_path=processed_data_path,
            protein_list=None,
            shuffle=False,
            split_csv=split_csv_path,
            split='test',
        )
        return train_loader, val_loader, test_loader

    # Fall back to the original random split
    proteins = [
        d for d in os.listdir(processed_data_path)
        if os.path.isdir(os.path.join(processed_data_path, d)) and
        os.path.exists(os.path.join(processed_data_path, d, "nuc"))
    ]

    np.random.seed(seed)
    np.random.shuffle(proteins)

    n = len(proteins)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_proteins = proteins[:train_end]
    val_proteins = proteins[train_end:val_end]
    test_proteins = proteins[val_end:]

    train_loader = get_dataloader(
        processed_data_path=processed_data_path,
        protein_list=train_proteins,
        shuffle=True,
    )

    val_loader = get_dataloader(
        processed_data_path=processed_data_path,
        protein_list=val_proteins,
        shuffle=False,
    )

    test_loader = get_dataloader(
        processed_data_path=processed_data_path,
        protein_list=test_proteins,
        shuffle=False,
    )

    return train_loader, val_loader, test_loader
