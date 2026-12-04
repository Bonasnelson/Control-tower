from __future__ import annotations

from typing import Any

import numpy as np

ArrayLike = Any

def to_numpy(arr: ArrayLike) -> np.ndarray:
    if hasattr(arr, 'detach'):
        return arr.detach().cpu().numpy().astype(np.float32)
    
    return np.asarray(arr, dtype=np.float32)