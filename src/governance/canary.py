from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)
ArrayLike = Any

def _to_numpy(arr: ArrayLike) -> np.ndarray:
    if hasattr(arr, 'detach'):
        return arr.detach().cpu().numpy().astype(np.float32)
    
    return np.asarray(arr, dtype=np.float32)

def _freeze(arr: ArrayLike) -> np.ndarray:
    out = np.array(_to_numpy(arr), dtype=np.float32, copy=True)
    out.flags.writeable = False
    
    return out

def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()

@dataclass
class CanaryReport:
    passed: bool
    decision: str
    version_id: str
    metrics: Dict[str, float]
    recall_delta: float = 0.0
    fpr_delta: float = 0.0
    reason: str = ''

class CanaryEvaluator:
    def __init__(
        self,
        X_good: ArrayLike,
        X_bad: ArrayLike,
        *,
        threshold: float = 0.5,
    ) -> None:
        self.X_good = _freeze(X_good)
        self.X_bad = _freeze(X_bad)
        self.threshold = float(threshold)

    def evaluate(
        self,
        model_or_fn: Any,
        *,
        threshold: Optional[float] = None,
    ) -> Dict[str, float]:
        thr = self.threshold if threshold is None else float(threshold)
        scorer: Callable[[np.ndarray], ArrayLike] = (
            model_or_fn.score_samples if hasattr(model_or_fn, 'score_samples') else model_or_fn
        )
        good_scores = _to_numpy(scorer(self.X_good)).reshape(-1)
        bad_scores = _to_numpy(scorer(self.X_bad)).reshape(-1)

        recall = float((bad_scores >= thr).mean()) if len(bad_scores) else 0.0
        fpr = float((good_scores >= thr).mean()) if len(good_scores) else 0.0

        return {'recall': recall, 'fpr': fpr}

class CanaryGovernanceManager:
    def __init__(
        self,
        ckpt_dir: str | Path,
        evaluator: CanaryEvaluator,
        *,
        max_recall_drop: float = 0.05,
    ) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.evaluator = evaluator
        self.max_recall_drop = float(max_recall_drop)
        self.latest_version: Optional[str] = None
        self.baseline_metrics: Optional[Dict[str, float]] = None
        self.audit_log: List[Dict[str, Any]] = []

    def save_checkpoint(
        self,
        model: Any,
        version_id: str,
        metrics: Optional[Mapping[str, float]] = None,
    ) -> Path:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = self.ckpt_dir / f'{version_id}.pt'
        meta_path = self.ckpt_dir / f'{version_id}.json'

        torch.save(model.state_dict(), ckpt_path)
        metadata = {
            'version_id': version_id,
            'timestamp': _utc_now(),
            'metrics': dict(metrics or {}),
        }
        meta_path.write_text(json.dumps(metadata, indent=2), encoding='utf-8')

        return ckpt_path

    def rollback(self, model: Any, version_id: str) -> Any:
        ckpt_path = self.ckpt_dir / f'{version_id}.pt'
        if not ckpt_path.is_file():
            raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')
        state = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        model.load_state_dict(state)

        return model

    def evaluate_and_commit(
        self,
        model: Any,
        version_id: str,
        *,
        score_fn: Optional[Callable[[np.ndarray], ArrayLike]] = None,
        threshold: Optional[float] = None,
    ) -> CanaryReport:
        metrics = self.evaluator.evaluate(
            score_fn if score_fn is not None else model,
            threshold=threshold,
        )
        timestamp = _utc_now()

        if self.baseline_metrics is None:
            recall_delta = 0.0
            fpr_delta = 0.0
            degraded = False
        else:
            recall_delta = metrics['recall'] - self.baseline_metrics['recall']
            fpr_delta = metrics['fpr'] - self.baseline_metrics['fpr']
            degraded = (self.baseline_metrics['recall'] - metrics['recall']) > self.max_recall_drop

        if degraded and self.latest_version is not None:
            prev_version = self.latest_version
            self.rollback(model, prev_version)
            reason = (
                f'Canary recall dropped by {-recall_delta:.4f} '
                f'(max_recall_drop={self.max_recall_drop:.4f}); rolled back to {prev_version}'
            )
            logger.warning(reason)
            self.audit_log.append(
                {
                    'version_id': version_id,
                    'timestamp': timestamp,
                    'decision': 'ROLLED_BACK',
                    'metrics': dict(metrics),
                    'recall_delta': recall_delta,
                    'fpr_delta': fpr_delta,
                    'restored_version': prev_version,
                }
            )

            return CanaryReport(
                passed=False,
                decision='ROLLED_BACK',
                version_id=version_id,
                metrics=metrics,
                recall_delta=recall_delta,
                fpr_delta=fpr_delta,
                reason=reason,
            )

        self.save_checkpoint(model, version_id, metrics)
        self.latest_version = version_id
        self.baseline_metrics = dict(metrics)
        self.audit_log.append(
            {
                'version_id': version_id,
                'timestamp': timestamp,
                'decision': 'ACCEPTED',
                'metrics': dict(metrics),
                'recall_delta': recall_delta,
                'fpr_delta': fpr_delta,
                'restored_version': None,
            }
        )

        return CanaryReport(
            passed=True,
            decision='ACCEPTED',
            version_id=version_id,
            metrics=metrics,
            recall_delta=recall_delta,
            fpr_delta=fpr_delta,
        )