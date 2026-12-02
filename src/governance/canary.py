from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

@dataclass
class CanaryReport:
    passed: bool
    metrics: Mapping[str, float]
    reason: str = ""

class CanaryGovernanceManager:
    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

    def evaluate_canary(self, model: Any, canary_data: Any) -> CanaryReport:
        raise NotImplementedError(
            "CanaryGovernanceManager.evaluate_canary is not yet implemented."
        )

    def save_checkpoint(self, model: Any, tag: str) -> Path:
        raise NotImplementedError(
            "CanaryGovernanceManager.save_checkpoint is not yet implemented."
        )

    def rollback(self, model: Any, tag: str) -> Any:
        raise NotImplementedError(
            "CanaryGovernanceManager.rollback is not yet implemented."
        )