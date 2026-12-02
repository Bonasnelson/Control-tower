from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import numpy as np


@dataclass
class EllipticTimestep:
    timestep: int
    X: np.ndarray
    y: np.ndarray
    edge_index: Optional[np.ndarray] = None
    feature_names: Tuple[str, ...] = ()


def load_elliptic_stream(
    raw_dir: str | Path,
    start_step: int = 1,
    end_step: int = 49,
) -> Iterator[EllipticTimestep]:
    raise NotImplementedError("Elliptic step-by-step stream loader is not yet implemented.")
