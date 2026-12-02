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

def load_philadelphia(
    raw_dir: str | Path,
    num_experiences: int = 10,
    seed: int = 42,
) -> Iterator[ExperienceBatch]:
    pass

def load_chicago(
    raw_dir: str | Path,
    num_experiences: int = 10,
    seed: int = 42,
) -> Iterator[ExperienceBatch]:
    pass