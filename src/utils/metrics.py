from __future__ import annotations

from typing import Sequence

import numpy as np

def compute_auprc(y_true: np.ndarray, y_scores: np.ndarray) -> float:
    raise NotImplementedError("compute_auprc is not yet implemented.")

def compute_recall_at_k(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    fraction: float = 0.01,
) -> float:
    raise NotImplementedError("compute_recall_at_k is not yet implemented.")

def compute_forgetting(metric_matrix: np.ndarray) -> float:
    raise NotImplementedError("compute_forgetting is not yet implemented.")

def compute_reason_code_accuracy(
    predicted_reasons: Sequence[Sequence[str]],
    ground_truth_reasons: Sequence[Sequence[str]],
) -> float:
    raise NotImplementedError("compute_reason_code_accuracy is not yet implemented.")