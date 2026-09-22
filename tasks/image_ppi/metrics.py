from __future__ import annotations

import numpy as np


def auroc(labels: np.ndarray, probs: np.ndarray) -> float:
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1, dtype=np.float64)
    pos = labels == 1
    n_pos = int(pos.sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, probs: np.ndarray) -> float:
    order = np.argsort(-probs)
    y = labels[order]
    n_pos = int((y == 1).sum())
    if n_pos == 0:
        return float("nan")
    tp = np.cumsum(y == 1)
    fp = np.cumsum(y == 0)
    precision = tp / np.maximum(tp + fp, 1)
    return float((precision * (y == 1)).sum() / n_pos)
