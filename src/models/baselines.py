from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

class BaseAnomalyModel(ABC):
    @abstractmethod
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BaseAnomalyModel":
        """Fit or update the model on an experience."""

    @abstractmethod
    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Return anomaly scores (higher indicates more anomalous)."""


class SELBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "SELBaseline":
        raise NotImplementedError("SELBaseline.fit is not yet implemented.")

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("SELBaseline.score_samples is not yet implemented.")


class JELBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "JELBaseline":
        raise NotImplementedError("JELBaseline.fit is not yet implemented.")

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("JELBaseline.score_samples is not yet implemented.")

class IsolationForestBaseline(BaseAnomalyModel):
    def fit(
        self, X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> "IsolationForestBaseline":
        raise NotImplementedError("IsolationForestBaseline.fit is not yet implemented.")

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError(
            "IsolationForestBaseline.score_samples is not yet implemented."
        )

class XGBoostBaseline(BaseAnomalyModel):
    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "XGBoostBaseline":
        raise NotImplementedError("XGBoostBaseline.fit is not yet implemented.")

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError("XGBoostBaseline.score_samples is not yet implemented.")