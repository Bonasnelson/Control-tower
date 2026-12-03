from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

import numpy as np
from scipy.stats import rankdata

ArrayLike = Any

def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if hasattr(arr, 'detach'):
        return arr.detach().cpu().numpy().astype(np.float32)
    
    return np.asarray(arr, dtype=np.float32)

def element_bce(
    x: ArrayLike,
    x_hat: ArrayLike,
    *,
    eps: float = 1e-7,
) -> np.ndarray:
    x_arr = _to_numpy(x)
    p = np.clip(_to_numpy(x_hat), eps, 1.0 - eps)

    return -(x_arr * np.log(p) + (1.0 - x_arr) * np.log(1.0 - p)).astype(np.float32)

def reconstruction_score(
    x: ArrayLike,
    x_hat: ArrayLike,
    *,
    eps: float = 1e-7,
) -> np.ndarray:
    err = element_bce(x, x_hat, eps=eps)
    if err.ndim == 1:
        return err.astype(np.float32)
    
    return err.reshape(err.shape[0], -1).sum(axis=1).astype(np.float32)

def surprisal_score(
    x: ArrayLike,
    x_hat: ArrayLike,
    ref_mean: Optional[ArrayLike] = None,
    ref_std: Optional[ArrayLike] = None,
    *,
    field_slices: Optional[Sequence[slice]] = None,
    reduce: Optional[str] = 'mean',
    eps: float = 1e-8,
) -> np.ndarray:
    err = element_bce(x, x_hat)
    if err.ndim == 1:
        err = err[:, None]
    if field_slices is not None:
        err = np.stack([err[:, sl].sum(axis=1) for sl in field_slices], axis=1)

    mu = err.mean(axis=0) if ref_mean is None else _to_numpy(ref_mean)
    sig = err.std(axis=0) if ref_std is None else _to_numpy(ref_std)
    z = ((err - mu) / (sig + eps)).astype(np.float32)

    if reduce is None:
        return z
    if reduce == 'mean':
        return z.mean(axis=1).astype(np.float32)
    if reduce == 'sum':
        return z.sum(axis=1).astype(np.float32)
    if reduce == 'max':
        return z.max(axis=1).astype(np.float32)
    
    raise ValueError(f'Unknown reduce: {reduce}')

def latent_distance_score(
    z: ArrayLike,
    ref_mean: ArrayLike,
    ref_cov_inv: Optional[ArrayLike] = None,
) -> np.ndarray:
    diff = _to_numpy(z) - _to_numpy(ref_mean)
    if diff.ndim == 1:
        diff = diff[:, None]
    if ref_cov_inv is None:
        return np.linalg.norm(diff, axis=1).astype(np.float32)
    cov_inv = _to_numpy(ref_cov_inv)
    sq = np.einsum('ni,ij,nj->n', diff, cov_inv, diff)

    return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)

def _calibrate(scores: np.ndarray, method: str, eps: float) -> np.ndarray:
    if method == 'zscore':
        return (scores - scores.mean()) / (scores.std() + eps)
    if method == 'minmax':
        return (scores - scores.min()) / (scores.max() - scores.min() + eps)
    if method == 'rank':
        return rankdata(scores, method='average').astype(np.float32) / max(len(scores), 1)
    
    raise ValueError(f'Unknown calibration method: {method}')

def fuse_scores(
    components: Mapping[str, ArrayLike],
    weights: Optional[Mapping[str, float]] = None,
    *,
    method: str = 'zscore',
    eps: float = 1e-8,
) -> np.ndarray:
    if not components:
        raise ValueError('components must not be empty')
    names = list(components.keys())
    w_map = weights if weights is not None else {k: 1.0 / len(names) for k in names}
    terms = [
        float(w_map.get(k, 0.0)) * _calibrate(_to_numpy(components[k]).reshape(-1), method, eps)
        for k in names
    ]
    
    return np.sum(terms, axis=0, dtype=np.float32)