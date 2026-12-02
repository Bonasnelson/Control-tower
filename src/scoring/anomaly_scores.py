from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

def reconstruction_score(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
        pass

def surprisal_score(log_probs: np.ndarray) -> np.ndarray:
        pass

def latent_distance_score(
    z: np.ndarray,
    reference_mean: np.ndarray,
    reference_cov_inv: Optional[np.ndarray] = None,
) -> np.ndarray:
        pass

def fuse_scores(
    components: Mapping[str, np.ndarray],
    weights: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
        pass