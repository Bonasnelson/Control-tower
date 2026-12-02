from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

class BaseAnomalyModel(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'BaseAnomalyModel':
        pass

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        pass

class SELBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'SELBaseline':
        pass

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        pass

class JELBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'JELBaseline':
        pass

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        pass

class IsolationForestBaseline(BaseAnomalyModel):
    def fit(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> 'IsolationForestBaseline':
        pass

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        pass

class XGBoostBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> 'XGBoostBaseline':
        pass

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        pass