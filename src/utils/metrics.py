from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import average_precision_score

def compute_auprc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_scores, dtype=np.float64).reshape(-1)
    if len(y) == 0 or int((y == 1).sum()) == 0:
        return 0.0
    
    return float(average_precision_score(y, s))

def compute_recall_at_k(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    fraction: float = 0.01,
) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_scores, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())

    if len(y) == 0 or n_pos == 0:
        return 0.0
    
    k = max(1, min(len(y), int(np.ceil(len(y) * fraction))))
    top_idx = np.argsort(-s, kind='stable')[:k]

    return float((y[top_idx] == 1).sum() / n_pos)

def compute_alert_volume_at_recall(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    target_recall: float = 0.8,
) -> int:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_scores, dtype=np.float64).reshape(-1)
    n_pos = int((y == 1).sum())
    
    if len(y) == 0 or n_pos == 0:
        return 0
    
    order = np.argsort(-s, kind='stable')
    cum_pos = np.cumsum(y[order] == 1)
    needed = max(1, int(np.ceil(target_recall * n_pos)))
    hits = np.flatnonzero(cum_pos >= needed)

    return int(hits[0] + 1) if len(hits) > 0 else len(y)

def compute_forgetting(metric_matrix: np.ndarray) -> float:
    arr = np.asarray(metric_matrix, dtype=np.float64)
    
    if arr.ndim == 1:
        if len(arr) < 2:
            return 0.0
        return float(max(0.0, np.nanmax(arr[:-1]) - arr[-1]))
    
    if arr.ndim == 2:
        if arr.shape[0] < 2 or arr.shape[1] < 2:
            return 0.0
        best_prev = np.nanmax(arr[:-1, :-1], axis=0)
        diffs = np.maximum(0.0, best_prev - arr[-1, :-1])
    
        return float(np.nanmean(diffs))
    
    raise ValueError(f'Expected 1D or 2D metric array, got shape {arr.shape}')

def compute_reason_code_accuracy(
    pred_reasons: Sequence[Sequence[str]],
    gt_reasons: Sequence[Sequence[str]],
) -> float:
    hits = 0
    total = 0

    for pred, gt in zip(pred_reasons, gt_reasons):
        if not gt:
            continue
        total += 1
        if set(pred) & set(gt):
            hits += 1

    return float(hits / total) if total > 0 else 0.0