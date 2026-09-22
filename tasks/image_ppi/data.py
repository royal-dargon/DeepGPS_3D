from __future__ import annotations

import glob
import hashlib
import os
import random
from collections import OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Literal, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Optional legacy image root used to rewrite absolute paths recorded in the pair CSV.
# Configure via the DEEPGPS3D_LEGACY_IMAGE_ROOT env var; empty default disables the rewrite.
LEGACY_ROOT = os.environ.get("DEEPGPS3D_LEGACY_IMAGE_ROOT", "")
CURRENT_ROOT = str(PROJECT_ROOT)


Shape3D = Tuple[int, int, int]
DataMode = Literal["real", "generated", "mixed"]
Modality = Literal["image", "sequence", "multimodal"]


def parse_shape(value: str | Iterable[int]) -> Shape3D:
    if isinstance(value, str):
        parts = [int(x) for x in value.replace("x", ",").split(",") if x.strip()]
    else:
        parts = [int(x) for x in value]
    if len(parts) != 3 or any(x <= 0 for x in parts):
        raise ValueError(f"target shape must contain three positive integers, got {value!r}")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _key_suffix(path_text: str) -> tuple[str, str]:
    file_part, sep, key = str(path_text).partition("::")
    return file_part, key if sep else ""


def _join_key(path_text: str, key: str) -> str:
    return f"{path_text}::{key}" if key else path_text


def _stable_rng(seed: int, *parts: object) -> random.Random:
    payload = "::".join(str(p) for p in (seed, *parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return random.Random(int.from_bytes(digest[:8], "big", signed=False))


def resolve_existing_path(
    path_text: str,
    protein_name: str | None = None,
    kind: str | None = None,
    search_roots: Sequence[Path] | None = None,
) -> str:
    file_part, key = _key_suffix(str(path_text))
    candidates = [file_part]
    if LEGACY_ROOT and LEGACY_ROOT in file_part:
        candidates.append(file_part.replace(LEGACY_ROOT, CURRENT_ROOT))
        candidates.append(file_part.replace(LEGACY_ROOT, str(PROJECT_ROOT / "data" / "process_data")))
    if "/src/DeepGPS_3D/" in file_part:
        candidates.append(file_part.replace("/src/DeepGPS_3D/", "/src/re_DeepGPS3D/"))
    if "/output/" in file_part and protein_name:
        candidates.append(str(PROJECT_ROOT / "data" / "process_data" / protein_name / Path(file_part).name))

    for cand in candidates:
        if cand and os.path.exists(cand):
            return _join_key(cand, key)

    base = Path(file_part).name
    if protein_name:
        if kind in {"pro", "nuc"} or base.endswith("_pro.npy") or base.endswith("_nuc.npy"):
            subdir = kind if kind in {"pro", "nuc"} else ("pro" if base.endswith("_pro.npy") else "nuc")
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / subdir / base
            if candidate.exists():
                return _join_key(str(candidate), key)
        if kind == "embedding" or base.endswith("_embedding.npz") or "_esm_" in base:
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / base
            if candidate.exists():
                return _join_key(str(candidate), key)

    roots = list(search_roots) if search_roots is not None else [
        PROJECT_ROOT / "data" / "process_data",
        PROJECT_ROOT / "generated_images",
        PROJECT_ROOT / "output" / "0209" / "results_0226_2" / "eval_preds",
    ]
    for root in roots:
        if not root.exists():
            continue
        candidate = root / base
        if candidate.exists():
            return _join_key(str(candidate), key)
        hits = list(root.rglob(base))
        if hits:
            return _join_key(str(hits[0]), key)

    raise FileNotFoundError(f"Unable to resolve path {path_text!r}")




@lru_cache(maxsize=262144)
def _cached_path_exists(path_text: str) -> bool:
    return os.path.exists(path_text)


@lru_cache(maxsize=262144)
def _resolve_existing_path_cached(path_text: str, protein_name: str | None = None, kind: str | None = None) -> str:
    file_part, key = _key_suffix(str(path_text))
    candidates = [file_part]
    if LEGACY_ROOT and LEGACY_ROOT in file_part:
        candidates.append(file_part.replace(LEGACY_ROOT, CURRENT_ROOT))
        candidates.append(file_part.replace(LEGACY_ROOT, str(PROJECT_ROOT / "data" / "process_data")))
    if "/src/DeepGPS_3D/" in file_part:
        candidates.append(file_part.replace("/src/DeepGPS_3D/", "/src/re_DeepGPS3D/"))
    if "/output/" in file_part and protein_name:
        candidates.append(str(PROJECT_ROOT / "data" / "process_data" / protein_name / Path(file_part).name))

    for cand in candidates:
        if cand and _cached_path_exists(cand):
            return _join_key(cand, key)

    base = Path(file_part).name
    if protein_name:
        if kind in {"pro", "nuc"} or base.endswith("_pro.npy") or base.endswith("_nuc.npy"):
            subdir = kind if kind in {"pro", "nuc"} else ("pro" if base.endswith("_pro.npy") else "nuc")
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / subdir / base
            if candidate.exists():
                return _join_key(str(candidate), key)
        if kind == "embedding" or base.endswith("_embedding.npz") or "_esm_" in base:
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / base
            if candidate.exists():
                return _join_key(str(candidate), key)

    roots = [
        PROJECT_ROOT / "data" / "process_data",
        PROJECT_ROOT / "generated_images",
        PROJECT_ROOT / "output" / "0209" / "results_0226_2" / "eval_preds",
    ]
    for root in roots:
        if not root.exists():
            continue
        candidate = root / base
        if candidate.exists():
            return _join_key(str(candidate), key)
        hits = list(root.rglob(base))
        if hits:
            return _join_key(str(hits[0]), key)

    raise FileNotFoundError(f"Unable to resolve path {path_text!r}")


def _resolve_existing_path_uncached(
    path_text: str,
    protein_name: str | None = None,
    kind: str | None = None,
    search_roots: Sequence[Path] | None = None,
) -> str:
    file_part, key = _key_suffix(str(path_text))
    candidates = [file_part]
    if LEGACY_ROOT and LEGACY_ROOT in file_part:
        candidates.append(file_part.replace(LEGACY_ROOT, CURRENT_ROOT))
        candidates.append(file_part.replace(LEGACY_ROOT, str(PROJECT_ROOT / "data" / "process_data")))
    if "/src/DeepGPS_3D/" in file_part:
        candidates.append(file_part.replace("/src/DeepGPS_3D/", "/src/re_DeepGPS3D/"))
    if "/output/" in file_part and protein_name:
        candidates.append(str(PROJECT_ROOT / "data" / "process_data" / protein_name / Path(file_part).name))

    for cand in candidates:
        if cand and _cached_path_exists(cand):
            return _join_key(cand, key)

    base = Path(file_part).name
    if protein_name:
        if kind in {"pro", "nuc"} or base.endswith("_pro.npy") or base.endswith("_nuc.npy"):
            subdir = kind if kind in {"pro", "nuc"} else ("pro" if base.endswith("_pro.npy") else "nuc")
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / subdir / base
            if candidate.exists():
                return _join_key(str(candidate), key)
        if kind == "embedding" or base.endswith("_embedding.npz") or "_esm_" in base:
            candidate = PROJECT_ROOT / "data" / "process_data" / protein_name / base
            if candidate.exists():
                return _join_key(str(candidate), key)

    roots = list(search_roots) if search_roots is not None else [
        PROJECT_ROOT / "data" / "process_data",
        PROJECT_ROOT / "generated_images",
        PROJECT_ROOT / "output" / "0209" / "results_0226_2" / "eval_preds",
    ]
    for root in roots:
        if not root.exists():
            continue
        candidate = root / base
        if candidate.exists():
            return _join_key(str(candidate), key)
        hits = list(root.rglob(base))
        if hits:
            return _join_key(str(hits[0]), key)

    raise FileNotFoundError(f"Unable to resolve path {path_text!r}")


def resolve_existing_path(
    path_text: str,
    protein_name: str | None = None,
    kind: str | None = None,
    search_roots: Sequence[Path] | None = None,
) -> str:
    if search_roots is None:
        return _resolve_existing_path_cached(path_text, protein_name=protein_name, kind=kind)
    return _resolve_existing_path_uncached(path_text, protein_name=protein_name, kind=kind, search_roots=search_roots)


def load_npz_or_array(
    path_text: str,
    protein_name: str | None = None,
    kind: str | None = None,
    preferred_keys: Sequence[str] = ("pred", "embedding"),
) -> np.ndarray:
    file_part, key = _key_suffix(path_text)
    resolved = resolve_existing_path(file_part, protein_name=protein_name, kind=kind)
    resolved_file, _ = _key_suffix(resolved)
    loaded = np.load(resolved_file)
    try:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            keys = [key] if key else list(preferred_keys) + list(loaded.files)
            seen: set[str] = set()
            for candidate_key in keys:
                if not candidate_key or candidate_key in seen:
                    continue
                seen.add(candidate_key)
                if candidate_key in loaded.files:
                    return np.asarray(loaded[candidate_key])
            if len(loaded.files) == 1:
                return np.asarray(loaded[loaded.files[0]])
            raise KeyError(f"NPZ keys {loaded.files} do not contain any of {keys}")
        if key:
            raise ValueError(f"Volume key was provided for non-NPZ file: {path_text!r}")
        return np.asarray(loaded)
    finally:
        if isinstance(loaded, np.lib.npyio.NpzFile):
            loaded.close()


def normalize_volume(x: np.ndarray) -> torch.Tensor:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3:
        raise ValueError(f"expected a 3D volume, got shape={x.shape}")
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.log1p(np.maximum(x, 0.0))
    t = torch.from_numpy(x).float().unsqueeze(0)
    mean = t.mean()
    std = t.std(unbiased=False).clamp_min(1e-6)
    return (t - mean) / std


def load_volume(path_text: str, target_shape: Shape3D, protein_name: str | None = None, kind: str | None = None) -> torch.Tensor:
    x = normalize_volume(load_npz_or_array(path_text, protein_name=protein_name, kind=kind, preferred_keys=("pred",)))
    if tuple(x.shape[-3:]) != tuple(target_shape):
        x = F.interpolate(x.unsqueeze(0), size=target_shape, mode="trilinear", align_corners=False).squeeze(0)
    return x.contiguous()


def load_embedding(path_text: str, protein_name: str | None = None) -> torch.Tensor:
    x = load_npz_or_array(path_text, protein_name=protein_name, kind="embedding", preferred_keys=("embedding",))
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1:
        x = x.reshape(-1)
    return torch.from_numpy(x).contiguous()


class _LRUCache:
    def __init__(self, max_items: int):
        self.max_items = int(max_items)
        self._items: OrderedDict[tuple, torch.Tensor] = OrderedDict()

    def get(self, key: tuple, loader):
        if self.max_items <= 0:
            return loader()
        if key in self._items:
            value = self._items.pop(key)
            self._items[key] = value
            return value
        value = loader()
        self._items[key] = value
        if len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return value


class VolumeCache(_LRUCache):
    def get(self, path_text: str, target_shape: Shape3D, protein_name: str | None = None, kind: str | None = None):  # type: ignore[override]
        resolved = resolve_existing_path(path_text, protein_name=protein_name, kind=kind)
        return super().get((resolved, target_shape), lambda: load_volume(resolved, target_shape, protein_name=protein_name, kind=kind))


class EmbeddingCache(_LRUCache):
    def get(self, path_text: str, protein_name: str | None = None):  # type: ignore[override]
        resolved = resolve_existing_path(path_text, protein_name=protein_name, kind="embedding")
        return super().get((resolved,), lambda: load_embedding(resolved, protein_name=protein_name))


def build_pair_catalog(pair_csv: str, split: str | None = None, collapse_views: bool = True) -> pd.DataFrame:
    df = pd.read_csv(pair_csv)
    required = {"gene_a", "gene_b", "label", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"pair CSV missing columns: {sorted(missing)}")
    if split is not None:
        df = df[df["split"].astype(str).eq(split)].copy()
    df["label"] = df["label"].astype(int)

    group_cols = ["gene_a", "gene_b", "label", "split"]
    if collapse_views:
        rows: list[dict] = []
        for _, gdf in df.groupby(group_cols, sort=True):
            row = gdf.iloc[0].to_dict()
            row["pair_row_count"] = int(len(gdf))
            row["pair_view_index"] = 0
            row["pair_view_count"] = int(len(gdf))
            rows.append(row)
        out = pd.DataFrame(rows)
    else:
        out = df.copy()
        out["pair_view_index"] = out.groupby(group_cols, sort=False).cumcount().astype(np.int64)
        out["pair_view_count"] = out.groupby(group_cols, sort=False)["label"].transform("size").astype(np.int64)
        out["pair_row_count"] = 1

    if out.empty:
        raise RuntimeError(f"No pair rows found in {pair_csv!r} for split={split!r}")

    out = out.sort_values(["split", "gene_a", "gene_b", "label"]).reset_index(drop=True)
    if "pair_id" in out.columns:
        try:
            out["pair_id"] = out["pair_id"].astype(np.int64)
        except Exception:
            out["pair_id"] = np.arange(1, len(out) + 1, dtype=np.int64)
    else:
        out.insert(0, "pair_id", np.arange(1, len(out) + 1, dtype=np.int64))
    return out


def _sort_asset_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for col in ["img_idx", "nuc_id"]:
        if col in frame.columns:
            frame[col] = frame[col].astype(str)
    sort_cols = [c for c in ["protein_name", "img_idx", "nuc_id", "output_path", "pro_file"] if c in frame.columns]
    if sort_cols:
        frame = frame.sort_values(sort_cols)
    return frame.reset_index(drop=True)


def _is_truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes", "y", "ok"}


def _has_value(value: object) -> bool:
    if value is None:
        return False
    try:
        if bool(pd.isna(value)):
            return False
    except Exception:
        pass
    return str(value).strip() != ""


def _metadata_csv_paths(value: str | None) -> list[Path]:
    if not value:
        return []
    paths: list[Path] = []
    seen: set[str] = set()
    for token in str(value).split(","):
        token = token.strip()
        if not token:
            continue
        raw_matches: list[str]
        if any(ch in token for ch in "*?[]"):
            raw_matches = sorted(glob.glob(token))
        elif Path(token).is_dir():
            raw_matches = [str(x) for x in sorted(Path(token).glob("generated_*_metadata.csv"))]
        else:
            raw_matches = [token]
        for match in raw_matches:
            key = str(Path(match))
            if key not in seen:
                seen.add(key)
                paths.append(Path(match))
    return paths


class ProteinAssetIndex:
    def __init__(
        self,
        real_split_csv: str,
        generated_metadata_csv: str | None = None,
        max_generated_per_protein: int = 0,
        max_real_per_protein: int = 16,
    ):
        self.real_split_csv = real_split_csv
        self.generated_metadata_csv = generated_metadata_csv
        self.max_generated_per_protein = int(max_generated_per_protein)
        self.max_real_per_protein = int(max_real_per_protein)
        self.protein_splits: dict[str, str] = {}

        real_df = pd.read_csv(real_split_csv)
        required = {"protein_name", "img_idx", "nuc_id", "nuc_file", "pro_file", "emb_file", "split"}
        missing = required - set(real_df.columns)
        if missing:
            raise ValueError(f"real split CSV missing columns: {sorted(missing)}")
        real_df = _sort_asset_frame(real_df)

        self.real_assets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        real_counts: dict[tuple[str, str], int] = defaultdict(int)
        for row in real_df.to_dict("records"):
            gene = str(row["protein_name"])
            split = str(row["split"])
            self.protein_splits.setdefault(gene, split)
            real_counts[(split, gene)] += 1
            if self.max_real_per_protein > 0 and real_counts[(split, gene)] > self.max_real_per_protein:
                continue
            asset = {
                "protein_name": gene,
                "split": split,
                "kind": "real",
                "img_idx": str(row.get("img_idx", "")),
                "nuc_id": str(row.get("nuc_id", "")),
                "nuc_file": str(row["nuc_file"]),
                "pro_file": str(row["pro_file"]),
                "embedding_path": str(row["emb_file"]),
                "source": "real",
            }
            asset["volume_path"] = asset["pro_file"]
            self.real_assets[split][gene].append(asset)

        self.generated_assets: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
        metadata_paths = _metadata_csv_paths(generated_metadata_csv)
        if metadata_paths:
            frames = []
            for metadata_path in metadata_paths:
                frame = pd.read_csv(metadata_path)
                frame["source_metadata_csv"] = str(metadata_path)
                frames.append(frame)
            gdf = pd.concat(frames, ignore_index=True)
            if "valid" in gdf.columns:
                gdf = gdf[gdf["valid"].map(_is_truthy)].copy()
            required_g = {"protein_name", "split", "output_path"}
            missing = required_g - set(gdf.columns)
            if missing:
                raise ValueError(f"generated metadata CSV missing columns: {sorted(missing)}")
            gdf = _sort_asset_frame(gdf)
            counts: dict[tuple[str, str], int] = defaultdict(int)
            for row in gdf.to_dict("records"):
                gene = str(row["protein_name"])
                split = str(row["split"])
                output_path = str(row.get("output_path", ""))
                if not output_path or not os.path.exists(output_path):
                    continue
                counts[(split, gene)] += 1
                if self.max_generated_per_protein > 0 and counts[(split, gene)] > self.max_generated_per_protein:
                    continue
                emb_file = str(row.get("emb_file", ""))
                asset = {
                    "protein_name": gene,
                    "split": split,
                    "kind": "generated",
                    "img_idx": str(row.get("img_idx", "")),
                    "nuc_id": str(row.get("nuc_id", "")),
                    "nuc_file": str(row.get("nuc_file", "")),
                    "pro_file": output_path,
                    "volume_path": _join_key(output_path, "pred"),
                    "embedding_path": emb_file if emb_file else f"{gene}_esm_650M_embedding.npz",
                    "source": "generated",
                    "output_path": output_path,
                }
                self.generated_assets[split][gene].append(asset)

    def _lookup_split(self, split: str, gene: str) -> str:
        split = str(split)
        gene = str(gene)
        if gene in self.real_assets.get(split, {}) or gene in self.generated_assets.get(split, {}):
            return split
        known = self.protein_splits.get(gene)
        if known:
            return known
        for candidate in ("test", "val", "train"):
            if gene in self.real_assets.get(candidate, {}) or gene in self.generated_assets.get(candidate, {}):
                return candidate
        return split

    def real_pool(self, split: str, gene: str) -> list[dict]:
        lookup = self._lookup_split(split, gene)
        return list(self.real_assets.get(lookup, {}).get(str(gene), []))

    def generated_pool(self, split: str, gene: str) -> list[dict]:
        lookup = self._lookup_split(split, gene)
        return list(self.generated_assets.get(lookup, {}).get(str(gene), []))

    def candidate_assets(
        self,
        split: str,
        gene: str,
        preferred_kind: DataMode,
        pair_id: int,
        epoch: int,
        generated_ratio: float = 0.5,
        allow_cross_mode_fallback: bool = False,
        view_index: int | None = None,
    ) -> list[dict]:
        real_pool = self.real_pool(split, gene)
        gen_pool = self.generated_pool(split, gene)
        rng = _stable_rng(13, split, gene, pair_id, epoch, preferred_kind, generated_ratio)

        def shuffled(pool: list[dict]) -> list[dict]:
            items = list(pool)
            rng.shuffle(items)
            return items

        def rotate(pool: list[dict]) -> list[dict]:
            items = list(pool)
            if view_index is None or not items:
                return shuffled(items)
            offset = int(view_index) % len(items)
            return items[offset:] + items[:offset]

        if preferred_kind == "real":
            out = rotate(real_pool)
            if allow_cross_mode_fallback:
                out.extend(rotate(gen_pool))
            return out
        if preferred_kind == "generated":
            out = rotate(gen_pool)
            if allow_cross_mode_fallback:
                out.extend(rotate(real_pool))
            return out

        use_generated = bool(gen_pool) and (rng.random() < float(generated_ratio))
        primary = gen_pool if use_generated else real_pool
        secondary = real_pool if use_generated else gen_pool
        out = rotate(primary)
        if allow_cross_mode_fallback:
            out.extend(rotate(secondary))
        return out

    def sample_asset(
        self,
        split: str,
        gene: str,
        preferred_kind: DataMode,
        pair_id: int,
        epoch: int,
        generated_ratio: float = 0.5,
        allow_fallback: bool = False,
        view_index: int | None = None,
    ) -> dict:
        candidates = self.candidate_assets(
            split,
            gene,
            preferred_kind,
            pair_id,
            epoch,
            generated_ratio=generated_ratio,
            allow_cross_mode_fallback=allow_fallback,
            view_index=view_index,
        )
        if not candidates:
            raise RuntimeError(f"No {preferred_kind} assets found for protein={gene!r}, split={split!r}")
        return candidates[0]


class PPIPairDataset(Dataset):
    def __init__(
        self,
        pair_frame: pd.DataFrame,
        real_split_csv: str,
        generated_metadata_csv: str | None = None,
        modality: Modality = "image",
        data_mode: DataMode = "real",
        generated_ratio: float = 0.5,
        target_shape: Shape3D = (32, 64, 64),
        cache_items: int = 64,
        seed: int = 42,
        max_generated_per_protein: int = 0,
        max_real_per_protein: int = 16,
        asset_index: ProteinAssetIndex | None = None,
    ):
        if modality not in {"image", "sequence", "multimodal"}:
            raise ValueError(f"Unsupported modality: {modality!r}")
        if data_mode not in {"real", "generated", "mixed"}:
            raise ValueError(f"Unsupported data_mode: {data_mode!r}")
        self.frame = pair_frame.reset_index(drop=True).copy()
        self.modality = modality
        self.data_mode = data_mode
        self.generated_ratio = float(generated_ratio)
        self.target_shape = target_shape
        self.seed = int(seed)
        self.epoch = 0
        self.volume_cache = VolumeCache(cache_items)
        self.embedding_cache = EmbeddingCache(cache_items)
        self.asset_index = asset_index or ProteinAssetIndex(
            real_split_csv,
            generated_metadata_csv,
            max_generated_per_protein=max_generated_per_protein,
            max_real_per_protein=max_real_per_protein,
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.frame)

    def _selected_mode(self, pair_id: int, gene_a: str, gene_b: str) -> DataMode:
        if self.data_mode in {"real", "generated"}:
            return self.data_mode
        rng = _stable_rng(self.seed, self.epoch, pair_id, gene_a, gene_b, "mode")
        return "generated" if rng.random() < self.generated_ratio else "real"

    @staticmethod
    def _row_real_asset(row: dict, side: str, gene: str, split: str) -> dict | None:
        pro_col = f"{side}_pro_file"
        nuc_col = f"{side}_nuc_file"
        emb_col = f"{side}_emb_file"
        if pro_col not in row or not _has_value(row.get(pro_col)):
            return None
        asset = {
            "protein_name": gene,
            "split": split,
            "kind": "real",
            "img_idx": str(row.get(f"{side}_img_idx", "")),
            "nuc_id": str(row.get(f"{side}_nuc_id", "")),
            "nuc_file": str(row.get(nuc_col, "")),
            "pro_file": str(row.get(pro_col, "")),
            "embedding_path": str(row.get(emb_col, "")),
            "source": "pair_row",
        }
        asset["volume_path"] = asset["pro_file"]
        return asset

    def _load_volume_with_fallback(
        self,
        split: str,
        gene: str,
        preferred_kind: DataMode,
        pair_id: int,
        row_asset: dict | None = None,
        view_index: int | None = None,
    ) -> tuple[dict, torch.Tensor]:
        candidates = self.asset_index.candidate_assets(
            split,
            gene,
            preferred_kind,
            pair_id,
            self.epoch,
            generated_ratio=self.generated_ratio,
            allow_cross_mode_fallback=self.data_mode == "mixed",
            view_index=view_index,
        )
        if row_asset is not None and preferred_kind == "real":
            candidates = [row_asset] + [x for x in candidates if str(x.get("volume_path", x.get("pro_file", ""))) != str(row_asset.get("volume_path", ""))]
        last_error: Exception | None = None
        for asset in candidates:
            try:
                kind = "generated" if str(asset.get("kind", "")).startswith("generated") else "pro"
                volume = self.volume_cache.get(asset.get("volume_path", ""), self.target_shape, protein_name=gene, kind=kind)
                return asset, volume
            except Exception as exc:
                last_error = exc
                continue
        raise RuntimeError(f"Unable to load a usable image volume for protein={gene!r}, split={split!r}") from last_error

    @staticmethod
    def _float_or_zero(value: object) -> float:
        try:
            if value == "" or value is None:
                return 0.0
            out = float(value)
            return 0.0 if np.isnan(out) else out
        except Exception:
            return 0.0

    def __getitem__(self, idx: int) -> dict:
        row = self.frame.iloc[idx].to_dict()
        pair_id = int(row.get("pair_id", idx + 1))
        gene_a = str(row["gene_a"])
        gene_b = str(row["gene_b"])
        split = str(row.get("protein_split", row.get("split", "")))
        label = torch.tensor(float(row["label"]), dtype=torch.float32)

        selected_mode = self._selected_mode(pair_id, gene_a, gene_b)
        pair_view_index = int(row.get("pair_view_index", 0) or 0)
        pair_view_count = int(row.get("pair_view_count", row.get("pair_row_count", 1)) or 1)
        a_image_asset: dict = {}
        b_image_asset: dict = {}

        actual_data_mode = selected_mode
        if self.modality in {"image", "multimodal"}:
            a_row_asset = self._row_real_asset(row, "a", gene_a, split)
            b_row_asset = self._row_real_asset(row, "b", gene_b, split)
            a_image_asset, a_volume = self._load_volume_with_fallback(split, gene_a, selected_mode, pair_id, row_asset=a_row_asset, view_index=pair_view_index)
            b_image_asset, b_volume = self._load_volume_with_fallback(split, gene_b, selected_mode, pair_id, row_asset=b_row_asset, view_index=pair_view_index)
            used_kinds = {str(a_image_asset.get("kind", "")), str(b_image_asset.get("kind", ""))}
            if used_kinds == {"generated"}:
                actual_data_mode = "generated"
            elif used_kinds == {"real"}:
                actual_data_mode = "real"
            else:
                actual_data_mode = "mixed"
        else:
            a_volume = b_volume = None

        a_real_asset = self.asset_index.sample_asset(split, gene_a, "real", pair_id, self.epoch)
        b_real_asset = self.asset_index.sample_asset(split, gene_b, "real", pair_id, self.epoch)

        out = {
            "pair_id": pair_id,
            "gene_a": gene_a,
            "gene_b": gene_b,
            "split": split,
            "label": label,
            "data_mode": actual_data_mode,
            "requested_data_mode": selected_mode,
            "pair_row_count": int(row.get("pair_row_count", 1)),
            "pair_view_index": pair_view_index,
            "pair_view_count": pair_view_count,
            "source": str(row.get("source", "")),
            "pval": self._float_or_zero(row.get("pval", 0.0)),
            "enrichment": self._float_or_zero(row.get("enrichment", 0.0)),
            "a_image_kind": a_image_asset.get("kind", ""),
            "b_image_kind": b_image_asset.get("kind", ""),
            "a_image_path": a_image_asset.get("volume_path", ""),
            "b_image_path": b_image_asset.get("volume_path", ""),
            "a_seq_path": a_real_asset.get("embedding_path", ""),
            "b_seq_path": b_real_asset.get("embedding_path", ""),
            "a_img_idx": a_image_asset.get("img_idx", ""),
            "a_nuc_id": a_image_asset.get("nuc_id", ""),
            "b_img_idx": b_image_asset.get("img_idx", ""),
            "b_nuc_id": b_image_asset.get("nuc_id", ""),
        }
        if self.modality in {"image", "multimodal"}:
            out["a_volume"] = a_volume
            out["b_volume"] = b_volume
        if self.modality in {"sequence", "multimodal"}:
            out["a_seq"] = self.embedding_cache.get(a_real_asset.get("embedding_path", ""), protein_name=gene_a)
            out["b_seq"] = self.embedding_cache.get(b_real_asset.get("embedding_path", ""), protein_name=gene_b)
        return out
