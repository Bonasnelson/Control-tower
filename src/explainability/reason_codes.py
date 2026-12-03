from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

ArrayLike = Any
FieldIndex = Union[slice, Sequence[int], int]

def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if hasattr(arr, 'detach'):
        return arr.detach().cpu().numpy().astype(np.float32)
    
    return np.asarray(arr, dtype=np.float32)

def aggregate_field_errors(
    bce_errs: ArrayLike,
    field_map: Mapping[str, FieldIndex],
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    if not field_map:
        raise ValueError('field_map must not be empty')
    err = _to_numpy(bce_errs)
    is_single = err.ndim == 1
    err_2d = err[None, :] if is_single else err

    names = tuple(field_map.keys())
    cols = []
    for idx in field_map.values():
        if isinstance(idx, int):
            cols.append(err_2d[:, idx])
        else:
            cols.append(err_2d[:, idx].sum(axis=1))
    agg = np.stack(cols, axis=1).astype(np.float32)
    
    return (agg[0], names) if is_single else (agg, names)

def extract_top_k_reasons(
    bce_errs: ArrayLike,
    field_map: Mapping[str, FieldIndex],
    k: int = 3,
) -> Union[List[str], List[List[str]]]:
    field_errs, names = aggregate_field_errors(bce_errs, field_map)
    top_k = max(0, min(k, len(names)))
    if field_errs.ndim == 1:
        order = np.argsort(-field_errs, kind='stable')[:top_k]
        return [names[int(i)] for i in order]
    order = np.argsort(-field_errs, axis=1, kind='stable')[:, :top_k]
    
    return [[names[int(i)] for i in row] for row in order]

def update_suppression_mask(
    labels: ArrayLike,
    *,
    discount: float = 0.5,
) -> np.ndarray:
    label = _to_numpy(labels).reshape(-1)

    return np.where(label == 0, float(discount), 1.0).astype(np.float32)

def suppress_repeat_fp(
    scores: ArrayLike,
    X: ArrayLike,
    normal_buf_X: ArrayLike,
    *,
    discount: float = 0.5,
    similarity_threshold: float = 0.9,
    eps: float = 1e-8,
) -> np.ndarray:
    s = _to_numpy(scores).reshape(-1).copy()
    x_arr = _to_numpy(X)
    ref = _to_numpy(normal_buf_X)
    if len(s) == 0 or len(ref) == 0:
        return s

    x_unit = x_arr / (np.linalg.norm(x_arr, axis=1, keepdims=True) + eps)
    ref_unit = ref / (np.linalg.norm(ref, axis=1, keepdims=True) + eps)
    max_sim = (x_unit @ ref_unit.T).max(axis=1)

    return np.where(max_sim >= similarity_threshold, s * float(discount), s).astype(np.float32)

def append_confirmed_normals(
    buffer: Optional[Mapping[str, ArrayLike]],
    X: ArrayLike,
    labels: ArrayLike,
    *,
    max_size: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    x_arr = _to_numpy(X)
    label = _to_numpy(labels).reshape(-1)
    normals = x_arr[label == 0].astype(np.float32)

    if buffer is None or len(buffer.get('X', ())) == 0:
        merged = normals
    else:
        prev = _to_numpy(buffer['X'])
        merged = np.vstack([prev, normals]).astype(np.float32) if len(normals) else prev

    if max_size is not None and len(merged) > max_size:
        merged = merged[-max_size:]

    return {'X': merged, 'y': np.zeros(len(merged), dtype=np.int64)}