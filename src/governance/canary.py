from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

@dataclass
class CanaryReport:
    passed: bool
    metrics: Mapping[str, float]
    reason: str = ''

class CanaryGovernanceManager:
    def __init__(self, checkpoint_dir: str | Path) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)

    def evaluate_canary(self, model: Any, canary_data: Any) -> CanaryReport:
        pass

    def save_checkpoint(self, model: Any, tag: str) -> Path:
        pass

    def rollback(self, model: Any, tag: str) -> Any:
        pass