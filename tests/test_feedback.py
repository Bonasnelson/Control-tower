"""M4: reason codes and simulated analyst feedback."""
from pathlib import Path

import numpy as np
import pytest

from controltower.data.payments import build_experiences, encode, inject_anomalies, load_yaml, select_top_departments
from controltower.feedback import AnalystFeedback, alert_indices, field_names
from controltower.training.loop import run_regime, score_records
from controltower.training.strategies import ReplayBuffer, combine_hooks
from test_pipeline import CFG, fake_payments

ROOT = Path(__file__).resolve().parents[1]
TRAIN = load_yaml(ROOT / "configs" / "train.yaml")


@pytest.fixture(scope="module")
def data():
    df, depts = select_top_departments(fake_payments(), 4)
    return encode(inject_anomalies(df, CFG, np.random.default_rng(0)), CFG, depts)


@pytest.fixture(scope="module")
def exps(data):
    scen = load_yaml(ROOT / "configs" / "scenarios" / "linear.yaml") | {"n_dept_samples_per_exp": 50}
    return build_experiences(data, scen, np.random.default_rng(0))


@pytest.fixture(scope="module")
def trained(data, exps):
    model, _ = run_regime("finetune", "masked", data, exps[:3], TRAIN["masked"] | {"epochs": 2}, seed=0)
    return model


def labels_of(data):
    return (data.group >= 1000).astype(np.int64)


def test_alert_indices_budget():
    s = np.arange(1000.0)
    a = alert_indices(s, 0.01)
    assert len(a) == 10 and set(a) == set(range(990, 1000))
    assert len(alert_indices(np.ones(5), 0.01)) == 1


def test_review_verdicts_reasons_and_memory(data, exps, trained):
    fb = AnalystFeedback(data, labels_of(data), {"budget": 0.1})
    idx = exps[9]
    s = score_records(trained, data, idx)
    out = fb.review(trained, idx, s)
    assert out["n_alerts"] == int(np.ceil(0.1 * len(idx)))
    assert out["n_alert_fraud"] + out["n_false_alerts"] + out["n_alert_unknown"] == out["n_alerts"]
    assert out["labels_used_total"] == out["n_alerts"]
    assert len(fb.confirmed_normal) == out["n_false_alerts"]
    assert (labels_of(data)[fb.confirmed_normal] == 0).all()
    names = set(field_names(data))
    assert all(len(a["reasons"]) == 3 and set(a["reasons"]) <= names for a in out["alerts"])


def test_unknown_labels_give_no_verdict(data, exps, trained):
    fb = AnalystFeedback(data, -np.ones(len(data), dtype=np.int64), {"budget": 0.1})
    out = fb.review(trained, exps[9], score_records(trained, data, exps[9]))
    assert out["n_alert_unknown"] == out["n_alerts"] and out["labels_used_total"] == 0
    assert len(fb.confirmed_normal) == 0


def test_rerank_discounts_only_near_confirmed(data, exps, trained):
    fb = AnalystFeedback(data, labels_of(data), {"budget": 0.1, "gamma": 0.5})
    idx = exps[9]
    s = score_records(trained, data, idx)
    same, st = fb.rerank(trained, idx, s)
    assert np.allclose(same, s) and st["n_near_confirmed"] == 0  # nothing confirmed yet
    fb.review(trained, idx, s)
    s2, st = fb.rerank(trained, idx, s)
    near = st["_near"]
    assert near[np.isin(idx, fb.confirmed_normal)].all()  # distance 0 to itself
    assert np.allclose(s2[near], 0.5 * s[near]) and np.allclose(s2[~near], s[~near])


def test_confirmed_normals_are_replayed(data, exps, trained):
    fb = AnalystFeedback(data, labels_of(data), {"budget": 0.1})
    fb.review(trained, exps[9], score_records(trained, data, exps[9]))
    buf = ReplayBuffer(data, 50, "random")
    hooks = combine_hooks(buf, fb)
    assert np.isin(fb.confirmed_normal, hooks.replay_indices()).all()
