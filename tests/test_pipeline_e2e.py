"""End-to-end pipeline (M1-M5, scripts/run_pipeline.py) on synthetic city and Elliptic data."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from controltower.data.payments import build_experiences, encode, inject_anomalies, load_yaml, select_top_departments
from test_elliptic import write_fake
from test_pipeline import CFG, fake_payments

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts" / "run_pipeline.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)

SMALL = {"gate": {"n_mmd": 100, "n_perm": 30, "chunk": 10, "ref_size": 200},
         "canary": {"n_good": 20, "max_bad": 5}, "elliptic": {"steps_per_experience": 2}}


def pcfg_small():
    p = copy.deepcopy(load_yaml(ROOT / "configs" / "pipeline.yaml"))
    for k, v in SMALL.items():
        p[k] |= v
    return p


def tcfg_small():
    t = copy.deepcopy(load_yaml(ROOT / "configs" / "train.yaml")["masked"])
    return t | {"epochs": 1, "buffer_size": 50}


@pytest.fixture(scope="module")
def city():
    df, depts = select_top_departments(fake_payments(), 4)
    data = encode(inject_anomalies(df, CFG, np.random.default_rng(0)), CFG, depts)
    scen = load_yaml(ROOT / "configs" / "scenarios" / "linear_spread.yaml") | {"n_dept_samples_per_exp": 50}
    exps = build_experiences(data, scen, np.random.default_rng(0))
    return data, exps, (data.group >= 1000).astype(np.int64), {"scenario": "linear_spread"}


@pytest.mark.parametrize("variant", ["full", "off", "fixed_threshold"])
def test_city_pipeline_all_modules(city, tmp_path, variant):
    rows, audit = rp.run_seed("synthetic", variant, 0, pcfg_small(), tcfg_small(), tmp_path, "", loaded=city,
                              log=lambda m: None)
    df = pd.DataFrame(rows)
    assert len(df) == len(city[1]) and list(df["experience"]) == list(range(1, len(city[1]) + 1))
    assert df["canary_decision"].isin(["accepted", "rolled_back"]).all()
    assert len(audit["canary_log"]) == len(df)
    later = df[df["n_fraud"] > 0]
    assert later["auprc"].between(0, 1).all()
    if variant == "off":
        assert "gate_decision" not in df and not audit["analyst_reviews"]
        assert (df["canary_decision"] == "accepted").all()  # rollback disabled
    else:
        assert df["gate_decision"].iloc[0] == "first"
        assert set(df["gate_decision"]) <= {"first", "stable", "regime_change", "anomaly"}
        assert (df["n_trained"] == df["n"] - df["gate_n_excluded"]).all()
        assert len(audit["analyst_reviews"]) == len(df) - 1
        assert all(len(a["reasons"]) == 3 for r in audit["analyst_reviews"] for a in r["alerts"])
    if variant == "fixed_threshold":
        assert df["canary_threshold"].nunique() == 1


def test_elliptic_pipeline_and_cli(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "elliptic"
    raw.mkdir(parents=True)
    write_fake(raw)
    pc = pcfg_small()
    monkeypatch.setattr(rp, "load_yaml", lambda path: pc if Path(path).name == "pipeline.yaml"
                        else load_yaml(path) | ({"masked": tcfg_small()} if Path(path).name == "train.yaml" else {}))
    out = tmp_path / "out"
    assert rp.main(["--dataset", "elliptic", "--seeds", "0", "--root", str(tmp_path), "--elliptic-root", str(raw),
                    "--out-dir", str(out), "--threads", "1", "--no-run-log"]) == 0
    df = pd.read_csv(out / "elliptic_full_s0.csv")
    audit = json.loads((out / "elliptic_full_s0_audit.json").read_text())
    assert len(df) >= 2 and "steps" in df and audit["canary"]["bad"] > 0
    assert audit["canary"]["bad_source"].startswith("known-fraud records of E1")
    assert len(audit["gate_reports"]) == len(df)
