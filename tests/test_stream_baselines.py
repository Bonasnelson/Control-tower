"""Week 4 baselines and runner options (controltower.stream_baselines, scripts/run_pipeline.py)."""
import copy
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from controltower.data.payments import build_experiences, encode, inject_anomalies, load_yaml, select_top_departments
from controltower.stream_baselines import alert_volume, retrain_window
from test_pipeline import CFG, fake_payments

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_pipeline_w4", ROOT / "scripts" / "run_pipeline.py")
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


def test_alert_volume():
    labels = np.array([0, 1, 0, 1, 0, 0, 0, 0, 0, 1])
    scores = np.array([9, 8, 7, 6, 5, 4, 3, 2, 1, 0], dtype=float)
    # fraud ranks 2, 4, 10: 80% of 3 -> need 3 -> all 10 records
    assert alert_volume(scores, labels, 0.8) == 1.0
    assert alert_volume(scores, labels, 0.5) == 0.4        # need 2 -> top 4
    assert np.isnan(alert_volume(scores, np.zeros(10), 0.8))
    perfect = np.where(labels == 1, 10.0, 0.0)
    assert alert_volume(perfect, labels, 0.8) == 0.3


def test_retrain_windows():
    assert retrain_window("sel", 4) == [4]
    assert retrain_window("jel", 2) == [0, 1, 2]
    assert retrain_window("window", 1) == [0, 1] and retrain_window("window", 5) == [3, 4, 5]
    assert [e for e in range(10) if retrain_window("quarterly", e) is not None] == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        retrain_window("continual", 0)


def test_overrides():
    p, t = {"strategy": {"replay_rule": "random"}}, {"mask_ratio": 0.3}
    rp.apply_overrides(p, t, ["train.mask_ratio=0.15", "strategy.replay_rule=none", "strategy.ewc=true",
                              "feedback.budget=0.02"])
    assert t["mask_ratio"] == 0.15 and p["strategy"] == {"replay_rule": "none", "ewc": True}
    assert p["feedback"]["budget"] == 0.02
    with pytest.raises(ValueError):
        rp.apply_overrides(p, t, ["nodot=1"])


@pytest.fixture(scope="module")
def city():
    df, depts = select_top_departments(fake_payments(), 4)
    data = encode(inject_anomalies(df, CFG, np.random.default_rng(0)), CFG, depts)
    scen = load_yaml(ROOT / "configs" / "scenarios" / "linear_spread.yaml") | {"n_dept_samples_per_exp": 50}
    return data, build_experiences(data, scen, np.random.default_rng(0)), (data.group >= 1000).astype(np.int64), {}


def cfgs():
    p = copy.deepcopy(load_yaml(ROOT / "configs" / "pipeline.yaml"))
    p["gate"] |= {"n_mmd": 100, "n_perm": 30, "chunk": 10, "ref_size": 200}
    p["canary"] |= {"n_good": 20, "max_bad": 5}
    t = copy.deepcopy(load_yaml(ROOT / "configs" / "train.yaml")["masked"]) | {"epochs": 1, "buffer_size": 50}
    return p, t


@pytest.mark.parametrize("regime", ["sel", "jel", "quarterly", "window", "iforest", "xgboost"])
def test_baseline_regimes(city, tmp_path, regime):
    p, t = cfgs()
    rows, audit = rp.run_seed("synthetic", "off", 0, p, t, tmp_path, "", loaded=city, log=lambda m: None,
                              regime=regime, scores_path=tmp_path / "s.npz", run_name=regime)
    df = pd.DataFrame(rows)
    assert len(df) == len(city[1]) and (df["name"] == regime).all() and (df["regime"] == regime).all()
    scored = df[df["n_fraud"] > 0]
    assert scored["auprc"].between(0, 1).all() and scored["alert_volume"].between(0, 1).all()
    z = np.load(tmp_path / "s.npz")
    assert {f"E{e}_score" for e in range(2, len(df) + 1)} <= set(z.files)
    if regime in ("iforest", "xgboost"):
        assert (df["canary_decision"] == "n/a").all() and not audit["canary_log"]
    else:
        assert (df["canary_decision"] == "accepted").all()  # rollback off for baselines
        trained = df["n_trained"] > 0
        if regime == "quarterly":
            assert list(df.index[trained]) == [0, 3, 6, 9]
        else:
            assert trained.all()


def test_baselines_need_modules_off(city, tmp_path):
    p, t = cfgs()
    with pytest.raises(ValueError):
        rp.run_seed("synthetic", "full", 0, p, t, tmp_path, "", loaded=city, regime="sel")


@pytest.mark.parametrize("sets,name", [(["strategy.replay_rule=none"], "sft"),
                                       (["strategy.replay_rule=none", "strategy.ewc=true"], "ewc"),
                                       (["strategy.replay_rule=filtered"], "filtered")])
def test_continual_variants(city, tmp_path, sets, name):
    p, t = cfgs()
    rp.apply_overrides(p, t, sets)
    rows, audit = rp.run_seed("synthetic", "full", 0, p, t, tmp_path, "", loaded=city, log=lambda m: None,
                              run_name=name)
    assert len(rows) == len(city[1]) and rows[0]["name"] == name
    assert (audit["buffer_mb"] is None) == ("strategy.replay_rule=none" in sets)


def test_scoring_ablation_reproduces_run(city, tmp_path):
    spec2 = importlib.util.spec_from_file_location("run_scoring_ablation", ROOT / "scripts" / "run_scoring_ablation.py")
    sa = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(sa)
    p, t = cfgs()
    rows, audit = rp.run_seed("synthetic", "full", 0, p, t, tmp_path, "", loaded=city, log=lambda m: None)
    pd.DataFrame(rows).to_csv(tmp_path / "run.csv", index=False)
    v = sa.model_in_effect(audit["canary_log"])
    assert sorted(v) == list(range(2, len(city[1]) + 2))  # the last version scores nothing
    df = sa.rescore(audit, tmp_path / "versions", p, loaded=city, log=lambda m: None)
    assert set(df["scorer"]) == set(sa.SCORERS) and len(df) == len(sa.SCORERS) * (len(city[1]) - 1)
    assert sa.check_against_run(df, tmp_path / "run.csv") < 1e-6


def test_model_in_effect_after_rollback():
    log = [{"experience": 1, "version": "r_v1", "decision": "accepted", "restored_version": None},
           {"experience": 2, "version": "r_v2", "decision": "rolled_back", "restored_version": "r_v1"},
           {"experience": 3, "version": "r_v3", "decision": "accepted", "restored_version": None}]
    spec2 = importlib.util.spec_from_file_location("rsa2", ROOT / "scripts" / "run_scoring_ablation.py")
    sa = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(sa)
    assert sa.model_in_effect(log) == {2: "r_v1", 3: "r_v1", 4: "r_v3"}


def test_queue_jobs_are_valid():
    spec3 = importlib.util.spec_from_file_location("run_queue", ROOT / "scripts" / "run_queue.py")
    q = importlib.util.module_from_spec(spec3)
    sys.modules["run_queue"] = q  # dataclasses look their module up
    spec3.loader.exec_module(q)
    jobs = q.build_jobs()
    assert len({j.key for j in jobs}) == len(jobs)  # one output per job
    pcfg = load_yaml(ROOT / "configs" / "pipeline.yaml")
    tcfg = load_yaml(ROOT / "configs" / "train.yaml")[pcfg["model"]]
    for j in jobs:
        args = j.args
        for flag, val in zip(args, args[1:]):
            if flag == "--variant":
                assert val in pcfg["variants"], j.key
            if flag == "--regime":
                assert val in rp.REGIMES, j.key
            if flag == "--set":  # no typo: the key must already exist
                section, name = val.split("=")[0].split(".")
                assert name in (tcfg if section == "train" else pcfg[section]), (j.key, val)
        if j.script == "run_pipeline.py":
            assert "--threads" in j.command(3) and str(j.out) in j.command(3)
    assert {j.group for j in jobs} == {"A1", "A2", "A3", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "C1", "T",
                                       "TU", "T2", "T3", "PU", "T4"}
    # test-4 pilot (#77): P_U = the test-2 periodic arm plus the frozen [UNK] prior, on the opened seeds 20-27 only
    pu = [j for j in jobs if j.group == "PU"]
    assert len(pu) == 16 and {j.seed for j in pu} == set(range(20, 28)) and all(j.out == q.PILOT_OUT for j in pu)
    assert all(j.args == q.T2_ARMS["t2_periodic"] + q.UNK_CHOSEN + q.CLEAN_DATA for j in pu)
    # small test 4 (#79): the five arms on fresh seeds 36-39 only, each identical to its test-2 / pilot arm
    t4 = [j for j in jobs if j.group == "T4"]
    assert len(t4) == 40 and {j.seed for j in t4} == set(range(36, 40)) and all(j.out == q.T4_OUT for j in t4)
    assert not {j.seed for j in t4} & {j.seed for j in jobs if j.group != "T4"}
    assert {j.name: j.args for j in t4 if j.name == "t4_periodic_unk"}["t4_periodic_unk"] ==         q.T2_ARMS["t2_periodic"] + q.UNK_CHOSEN + q.CLEAN_DATA
    # C1 (post-freeze, #59) is ``full`` plus EWC only: nothing else differs from the frozen system
    assert all(j.args == ["--variant", "full", "--set", "strategy.ewc=true"] for j in jobs if j.group == "C1")
    t = [j for j in jobs if j.group == "T"]  # clean test: 9 arms x 2 cities x 8 fresh seeds, own output dir
    assert len(t) == 144 and {j.seed for j in t} == set(range(10, 18)) and all(j.out == q.CLEAN_OUT for j in t)
    assert all("data.seed_injection=true" in j.args and "data.label_free_cap=true" in j.args for j in t)
    t2 = [j for j in jobs if j.group == "T2"]  # test 2: 4 arms x 2 cities x seeds 20-27, never a seen seed
    assert len(t2) == 64 and {j.seed for j in t2} == set(range(20, 28)) and all(j.out == q.T2_OUT for j in t2)
    assert all(j.seed == 0 and j.out == q.TUNE_OUT for j in jobs if j.group == "TU")
    t3 = [j for j in jobs if j.group == "T3"]  # test 3: 3 arms x 2 cities x seeds 28-35, never a seen seed
    assert len(t3) == 48 and {j.seed for j in t3} == set(range(28, 36)) and all(j.out == q.T3_OUT for j in t3)
    assert {j.args[:3] == ["--variant", "off", "--regime"] for j in t3 if "periodic" in j.name} == {True}
