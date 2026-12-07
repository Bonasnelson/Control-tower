"""M5: canary set, calibrated threshold, rollback and audit log."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from controltower.data.payments import build_experiences, encode, inject_anomalies, load_yaml, select_top_departments
from controltower.governance import CanaryGovernor, build_canary
from controltower.training.loop import run_regime, train_experience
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


def labels_of(data):
    return (data.group >= 1000).astype(np.int64)


def test_build_canary_uses_unused_fraud_and_holds_out(data, exps):
    good, bad, new_exps, src = build_canary(exps, labels_of(data), n_good=30, max_bad=10)
    assert len(good) == 30 and len(bad) == 10 and src.startswith("unused")
    assert (labels_of(data)[good] == 0).all() and (labels_of(data)[bad] == 1).all()
    used = np.concatenate(new_exps)
    assert not np.isin(np.concatenate([good, bad]), used).any()
    assert len(new_exps[0]) == len(exps[0]) - 30 and all(np.array_equal(a, b) for a, b in zip(new_exps[1:], exps[1:]))


def test_build_canary_falls_back_to_first_experience(data, exps):
    lab = np.zeros(len(data), dtype=np.int64)
    lab[exps[0][:5]] = 1  # fraud only inside E1
    good, bad, new_exps, src = build_canary(exps, lab, n_good=20, max_bad=3)
    assert len(bad) == 3 and src.startswith("known-fraud records of E1")
    assert not np.isin(bad, new_exps[0]).any()


@pytest.fixture()
def setup(data, exps, tmp_path):
    good, bad, ex, _ = build_canary(exps, labels_of(data), n_good=40, max_bad=20)
    model, _ = run_regime("finetune", "masked", data, ex[:2], TRAIN["masked"] | {"epochs": 2}, seed=0)
    return model, good, bad, ex, tmp_path


def test_calibrated_threshold_and_metrics(data, setup):
    model, good, bad, _, _ = setup
    gov = CanaryGovernor(data, good, bad, {"q": 0.9})
    m = gov.evaluate(model)
    assert 0 <= m["canary_recall"] <= 1 and m["canary_fpr"] <= 0.1 + 1e-9


def test_rollback_restores_weights_exactly(data, setup):
    model, good, bad, ex, tmp = setup
    gov = CanaryGovernor(data, good, bad, {"delta": 0.05}, version_dir=tmp / "v", run_id="t")
    first = gov.commit(model, 1)
    assert first["decision"] == "accepted" and (tmp / "v" / "t_v1.pt").exists()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():  # a destructive "update"
        for p in model.parameters():
            p.add_(torch.randn_like(p) * 5)
    gov.accepted_recall = 2.0  # force "degraded" for the test
    entry = gov.commit(model, 2)
    assert entry["decision"] == "rolled_back" and entry["restored_version"] == "t_v1"
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


def test_rollback_off_always_accepts(data, setup):
    model, good, bad, _, _ = setup
    gov = CanaryGovernor(data, good, bad, {"enabled": False})
    gov.commit(model, 1)
    gov.accepted_recall = 2.0
    e = gov.commit(model, 2)
    assert e["decision"] == "accepted" and e["degraded"] is True


def test_fixed_threshold_when_not_calibrated(data, setup):
    model, good, bad, ex, _ = setup
    gov = CanaryGovernor(data, good, bad, {"calibrate": False})
    t1 = gov.evaluate(model)["threshold"]
    train_experience(model, data, ex[2], TRAIN["masked"] | {"epochs": 1}, np.random.default_rng(0))
    assert gov.evaluate(model)["threshold"] == t1
    cal = CanaryGovernor(data, good, bad, {"calibrate": True})
    assert cal.evaluate(model)["threshold"] != t1


def test_audit_log_written(data, setup):
    model, good, bad, _, tmp = setup
    gov = CanaryGovernor(data, good, bad, run_id="t")
    gov.commit(model, 1, extra={"gate": "first"})
    gov.write_log(tmp / "audit.json")
    log = json.loads((tmp / "audit.json").read_text())
    assert log[0]["version"] == "t_v1" and log[0]["monitoring"] == {"gate": "first"}
    assert {"data", "validation", "decision"} <= set(log[0])
