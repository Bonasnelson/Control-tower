from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pytest

from experiments.run_ablations import (
    run_ablation_2_scoring,
    run_ablation_5_feedback,
    run_ablation_7_calibration,
    run_ablation_8_canary,
    run_baseline_comparison,
)
from scripts.export_tables import export_all_tables
from src.data.loaders import ExperienceBatch
from src.models.baselines import (
    run_isolation_forest,
    run_jel,
    run_quarterly_retrain,
    run_sel,
    run_sliding_window,
    run_xgboost,
)
from src.utils.metrics import (
    compute_alert_volume_at_recall,
    compute_auprc,
    compute_forgetting,
    compute_reason_code_accuracy,
    compute_recall_at_k,
)

def _make_synthetic_stream(seed: int = 0, n_exps: int = 4, dim: int = 8) -> List[ExperienceBatch]:
    rng = np.random.default_rng(seed)
    names = tuple(f'cat__f{i // 2}_v{i % 2}' for i in range(dim - 1)) + ('num__amount',)
    batches: List[ExperienceBatch] = []
    for exp_id in range(n_exps):
        X_tr_norm = rng.uniform(0.0, 0.3, size=(20, dim)).astype(np.float32)
        X_tr_anom = rng.uniform(0.7, 1.0, size=(4, dim)).astype(np.float32)
        X_train = np.vstack([X_tr_norm, X_tr_anom])
        y_train = np.concatenate([np.zeros(20, dtype=np.int64), np.ones(4, dtype=np.int64)])

        X_te_norm = rng.uniform(0.0, 0.3, size=(16, dim)).astype(np.float32)
        X_te_anom = rng.uniform(0.7, 1.0, size=(4, dim)).astype(np.float32)
        X_test = np.vstack([X_te_norm, X_te_anom])
        y_test = np.concatenate([np.zeros(16, dtype=np.int64), np.ones(4, dtype=np.int64)])

        batches.append(
            ExperienceBatch(
                exp_id=exp_id,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                feature_names=names,
            )
        )
    return batches


def test_metrics_helpers() -> None:
    y_true = np.array([0, 0, 0, 1, 1], dtype=np.int64)
    y_scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9], dtype=np.float32)

    assert compute_auprc(y_true, y_scores) == pytest.approx(1.0)
    assert compute_recall_at_k(y_true, y_scores, fraction=0.4) == pytest.approx(1.0)
    assert compute_alert_volume_at_recall(y_true, y_scores, target_recall=0.8) == 2
    assert compute_forgetting(np.array([0.9, 0.8, 0.6])) == pytest.approx(0.3)
    assert compute_reason_code_accuracy([['dept', 'amount'], ['vendor']], [['amount'], ['dept']]) == pytest.approx(0.5)


def test_all_baseline_runners_smoke() -> None:
    exps = _make_synthetic_stream(seed=0, n_exps=3)
    runners = [
        run_sel(exps, seed=0, n_epochs=2),
        run_jel(exps, seed=0, n_epochs=2),
        run_sliding_window(exps, window_size=2, seed=0, n_epochs=2),
        run_quarterly_retrain(exps, retrain_every=2, seed=0, n_epochs=2),
        run_isolation_forest(exps, seed=0, n_estimators=10),
        run_xgboost(exps, seed=0, n_estimators=10),
    ]
    for outputs in runners:
        assert len(outputs) == 3
        for exp, out in zip(exps, outputs):
            assert out['scores'].shape == (len(exp.X_test),)
            assert np.all(np.isfinite(out['scores']))

def test_ablations_and_export_tables_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    exps_by_seed = {0: _make_synthetic_stream(seed=0, n_exps=3), 1: _make_synthetic_stream(seed=1, n_exps=3)}
    res_dir = tmp_path / 'results'
    out_dir = tmp_path / 'tables'

    tables = {
        'syn_baselines': run_baseline_comparison(exps_by_seed, n_epochs=2, ds='syn', results_dir=res_dir),
        'syn_ablation2_scoring': run_ablation_2_scoring(exps_by_seed, n_epochs=2, ds='syn', results_dir=res_dir),
        'syn_ablation5_feedback': run_ablation_5_feedback(
            exps_by_seed, budgets=(2, 5), n_epochs=2, ds='syn', results_dir=res_dir
        ),
        'syn_ablation7_calibration': run_ablation_7_calibration(exps_by_seed, n_epochs=2, ds='syn', results_dir=res_dir),
        'syn_ablation8_canary': run_ablation_8_canary(exps_by_seed, n_epochs=2, ds='syn', results_dir=res_dir),
    }

    captured = capsys.readouterr().out
    assert '[syn] Ablation 2 (recon) | Seed 0 (1/2) | Exp 1/3 completed.' in captured

    assert set(tables['syn_baselines']['variant']) == {
        'sel', 'jel', 'sliding_window', 'quarterly_retrain', 'isolation_forest', 'xgboost'
    }
    assert set(tables['syn_ablation2_scoring']['variant']) == {'recon', 'surprisal', 'latent', 'fused'}
    assert set(tables['syn_ablation5_feedback']['variant']) == {'feedback_off', 'feedback_on_b2', 'feedback_on_b5'}
    assert set(tables['syn_ablation7_calibration']['variant']) == {'calibration_off', 'calibration_on'}
    assert set(tables['syn_ablation8_canary']['variant']) == {'canary_off', 'canary_on'}

    for name, df in tables.items():
        assert 'auprc_mean' in df.columns and 'auprc_std' in df.columns
        assert (res_dir / f'{name}.csv').is_file()
        assert (res_dir / f'{name}_steps.csv').is_file()

    exported = export_all_tables(res_dir, out_dir)
    assert len(exported) == len(tables)
    for md_path, tex_path in exported:
        md_text = md_path.read_text(encoding='utf-8')
        tex_text = tex_path.read_text(encoding='utf-8')
        assert '| Variant |' in md_text and '+/-' in md_text
        assert '\\toprule' in tex_text and '$\\pm$' in tex_text
