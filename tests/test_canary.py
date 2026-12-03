from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.governance.canary import CanaryEvaluator, CanaryGovernanceManager

def _make_canary_evaluator() -> CanaryEvaluator:
    X_good = np.array([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [0.6, 0.0]], dtype=np.float32)
    X_bad = np.array([[0.9, 0.0], [1.0, 0.0], [1.2, 0.0], [0.4, 0.0]], dtype=np.float32)
    return CanaryEvaluator(X_good, X_bad, threshold=0.5)

def _linear_score_fn(model: nn.Linear):
    def _score(X: np.ndarray) -> torch.Tensor:
        with torch.no_grad():
            return model(torch.from_numpy(X.copy())).squeeze(-1)

    return _score

def test_canary_evaluator_metrics_and_immutability() -> None:
    evaluator = _make_canary_evaluator()
    metrics = evaluator.evaluate(lambda X: X[:, 0])
    assert metrics['recall'] == pytest.approx(0.75)
    assert metrics['fpr'] == pytest.approx(0.25)

    with pytest.raises(ValueError):
        evaluator.X_good[0, 0] = 99.0
    with pytest.raises(ValueError):
        evaluator.X_bad[0, 0] = 99.0

def test_checkpoint_save_and_accept_when_metrics_hold(tmp_path: Path) -> None:
    evaluator = _make_canary_evaluator()
    manager = CanaryGovernanceManager(tmp_path, evaluator, max_recall_drop=0.05)

    model = nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 0.0]]))

    r0 = manager.evaluate_and_commit(model, 'exp_0', score_fn=_linear_score_fn(model))
    assert r0.passed and r0.decision == 'ACCEPTED'
    assert r0.metrics['recall'] == pytest.approx(0.75)
    assert (tmp_path / 'exp_0.pt').is_file()
    meta = json.loads((tmp_path / 'exp_0.json').read_text(encoding='utf-8'))
    assert meta['version_id'] == 'exp_0' and 'timestamp' in meta

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.3, 0.0]]))
    r1 = manager.evaluate_and_commit(model, 'exp_1', score_fn=_linear_score_fn(model))
    assert r1.passed and r1.decision == 'ACCEPTED'
    assert r1.recall_delta == pytest.approx(0.25)
    assert manager.latest_version == 'exp_1'
    assert [entry['decision'] for entry in manager.audit_log] == ['ACCEPTED', 'ACCEPTED']

def test_rollback_and_weight_restoration_on_degradation(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    evaluator = _make_canary_evaluator()
    manager = CanaryGovernanceManager(tmp_path, evaluator, max_recall_drop=0.05)

    model = nn.Linear(2, 1, bias=False)
    baseline_weights = torch.tensor([[1.0, 0.0]])
    with torch.no_grad():
        model.weight.copy_(baseline_weights)

    r0 = manager.evaluate_and_commit(model, 'exp_0', score_fn=_linear_score_fn(model))
    assert r0.decision == 'ACCEPTED'

    with torch.no_grad():
        model.weight.copy_(torch.tensor([[0.1, 0.0]]))

    with caplog.at_level(logging.WARNING):
        r1 = manager.evaluate_and_commit(model, 'exp_1', score_fn=_linear_score_fn(model))

    assert not r1.passed and r1.decision == 'ROLLED_BACK'
    assert r1.recall_delta == pytest.approx(-0.75)
    assert 'rolled back to exp_0' in caplog.text
    assert manager.latest_version == 'exp_0'
    assert torch.allclose(model.weight.detach(), baseline_weights)
    assert manager.audit_log[-1]['decision'] == 'ROLLED_BACK'
    assert manager.audit_log[-1]['restored_version'] == 'exp_0'