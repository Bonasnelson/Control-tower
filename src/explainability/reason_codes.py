from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

@dataclass
class ReasonCode:
    feature: str
    contribution: float
    rank: int

def extract_top_k_reasons(
    attributions: np.ndarray,
    feature_names: Sequence[str],
    k: int = 5,
) -> list[list[ReasonCode]]:
    pass

class AnalystFeedbackReranker:
    def update(self, feedback: Mapping[str, float]) -> None:
        pass

    def rerank(
        self,
        reasons: Sequence[ReasonCode],
        k: int = 5,
    ) -> list[ReasonCode]:
        pass