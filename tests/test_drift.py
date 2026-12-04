"""Drift gate (M3): statistics, decision table and its place in the training loop."""
from pathlib import Path

import numpy as np
import pytest

from controltower.data.payments import build_experiences, encode, inject_anomalies, load_yaml, select_top_departments
from controltower.drift import ADWIN, DriftGate, GateConfig, adwin_cut, decide, mmd_permutation_test
from controltower.training.loop import run_regime
from controltower.training.strategies import ReplayBuffer, combine_hooks
from test_pipeline import CFG, fake_payments

ROOT = Path(__file__).resolve().parents[1]
TRAIN = load_yaml(ROOT / "configs" / "train.yaml")
FAST = {"n_mmd": 200, "n_perm": 50, "chunk": 20, "ref_size": 300}


# --------------------------------------------------------------------------- statistics
def test_mmd_same_distribution_not_significant():
    rng = np.random.default_rng(0)
    _, p = mmd_permutation_test(rng.normal(size=(200, 4)), rng.normal(size=(200, 4)), 100, rng)
    assert p > 0.05


def test_mmd_shift_significant():
    rng = np.random.default_rng(0)
    mmd2, p = mmd_permutation_test(rng.normal(size=(200, 4)), rng.normal(0.7, 1, size=(200, 4)), 100, rng)
    assert mmd2 > 0 and p < 0.01


def test_adwin_detects_mean_shift_only():
    rng = np.random.default_rng(1)
    ad = ADWIN(0.002)
    assert not any(ad.update(v) for v in rng.normal(0, 1, 200))
    assert any(ad.update(v) for v in rng.normal(3, 1, 50))
    assert not adwin_cut(rng.normal(0, 1, 4000), rng.normal(0, 1, 4000), 100, 0.002, rng)
    assert adwin_cut(rng.normal(0, 1, 4000), rng.normal(1, 1, 4000), 100, 0.002, rng)


@pytest.mark.parametrize("p,cut,breadth,expected", [
    (0.5, False, 0.20, "stable"),        # no shift: stable, whatever the breadth
    (0.001, False, 0.20, "regime_change"),
    (0.5, True, 0.06, "regime_change"),  # an ADWIN cut alone also counts as a shift
    (0.001, False, 0.02, "anomaly"),
    (0.5, True, 0.01, "anomaly"),
])
def test_decision_table(p, cut, breadth, expected):
    assert decide(p, cut, breadth, alpha=0.01, beta=0.05) == expected


# --------------------------------------------------------------------------- gate on a model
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


def test_first_experience_trains_on_everything(data, exps, trained):
    gate = DriftGate(data, FAST)
    keep, rep = gate.assess(trained, 0, exps[0])
    assert rep.decision == "first" and np.array_equal(keep, exps[0]) and rep.n_excluded == 0


def test_stable_excludes_nothing(data, exps, trained, monkeypatch):
    import controltower.drift as drift
    monkeypatch.setattr(drift, "mmd_permutation_test", lambda *a, **k: (0.0, 1.0))
    monkeypatch.setattr(drift, "adwin_cut", lambda *a, **k: False)
    gate = DriftGate(data, FAST, reference=lambda: exps[0])
    keep, rep = gate.assess(trained, 1, exps[1])
    assert rep.decision == "stable" and np.array_equal(keep, exps[1]) and rep.n_excluded == 0


def test_anomaly_excludes_records_above_tau(data, exps, trained, monkeypatch):
    import controltower.drift as drift
    monkeypatch.setattr(drift, "mmd_permutation_test", lambda *a, **k: (1.0, 0.0))
    gate = DriftGate(data, FAST | {"beta": 1.01}, reference=lambda: exps[0])  # never broad -> anomaly
    keep, rep = gate.assess(trained, 9, exps[9])
    assert rep.decision == "anomaly"
    assert rep.n_excluded > 0 and len(keep) + rep.n_excluded == len(exps[9])
    assert not np.isin(gate.last_excluded, keep).any()
    assert rep.n_excluded_injected == int((data.group[gate.last_excluded] >= 1000).sum())


def test_regime_change_confirmation_uses_labels(data, exps, trained, monkeypatch):
    import controltower.drift as drift
    monkeypatch.setattr(drift, "mmd_permutation_test", lambda *a, **k: (1.0, 0.0))
    cfg = FAST | {"beta": 0.0}  # always broad -> regime change
    normal = np.zeros(len(data), dtype=np.int64)
    keep, rep = DriftGate(data, cfg, reference=lambda: exps[0], labels=normal).assess(trained, 9, exps[9])
    assert rep.decision == "regime_change" and rep.confirmed and len(keep) == len(exps[9])
    fraud = np.ones(len(data), dtype=np.int64)
    keep, rep = DriftGate(data, cfg, reference=lambda: exps[0], labels=fraud).assess(trained, 9, exps[9])
    assert rep.decision == "regime_change" and rep.confirmed is False and rep.n_excluded > 0


def test_excluded_records_never_enter_the_buffer(data, exps):
    cfg = TRAIN["masked"] | {"epochs": 1}
    buf = ReplayBuffer(data, 100, "random", seed=0)
    gate = DriftGate(data, FAST | {"alpha": 1.01}, reference=buf.replay_indices)  # always "shift"
    excluded = []
    orig = gate.assess

    def spy(*a, **k):
        out = orig(*a, **k)
        excluded.append(gate.last_excluded)
        return out

    gate.assess = spy
    run_regime("finetune", "masked", data, exps, cfg, seed=0, hooks=combine_hooks(gate, buf))
    excluded = np.concatenate(excluded)
    assert len(excluded) > 0
    assert not np.isin(buf.replay_indices(), excluded).any()
    assert len(gate.reports) == len(exps)


def test_reproducible(data, exps, trained):
    a = DriftGate(data, FAST, reference=lambda: exps[0], seed=3).assess(trained, 1, exps[1])[1]
    b = DriftGate(data, FAST, reference=lambda: exps[0], seed=3).assess(trained, 1, exps[1])[1]
    da, db = a.as_dict(), b.as_dict()
    da.pop("seconds"), db.pop("seconds")
    assert da == db


def test_config_from_dict_ignores_unknown_keys():
    assert GateConfig.from_dict({"alpha": 0.05, "nope": 1}).alpha == 0.05
