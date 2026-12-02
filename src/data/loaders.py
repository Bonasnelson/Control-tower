from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np

@dataclass
class ExperienceBatch:
    experience_id: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: Tuple[str, ...] = ()

def load_philadelphia_stream(
    raw_dir: str | Path,
    num_experiences: int = 10,
    seed: int = 42,
) -> Iterator[ExperienceBatch]:
    raise NotImplementedError("Philadelphia 10-experience loader is not yet implemented.")

def load_chicago_stream(
    raw_dir: str | Path,
    num_experiences: int = 10,
    seed: int = 42,
) -> Iterator[ExperienceBatch]:
    raise NotImplementedError("Chicago 10-experience loader is not yet implemented.")