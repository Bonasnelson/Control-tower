from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

def reconstruction_score(x: np.ndarray, x_hat: np.ndarray) -> np.ndarray:
    raise NotImplementedError("reconstruction_score is not yet implemented.")

def surprisal_score(log_probs: np.ndarray) -> np.ndarray:
    raise NotImplementedError("surprisal_score is not yet implemented.")

def latent_distance_score(
    z: np.ndarray,
    reference_mean: np.ndarray,
    reference_cov_inv: Optional[np.ndarray] = None,
) -> np.ndarray:
    raise NotImplementedError("latent_distance_score is not yet implemented.")

def fuse_scores(
    components: Mapping[str, np.ndarray],
    weights: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
    raise NotImplementedError("fuse_scores is not yet implemented.")