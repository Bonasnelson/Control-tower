"""Clean confirmatory test (docs/design/clean_test_prereg.md, changelog #61): L1 label-free cap, O1 persistent
AdamW, F1 reason-code re-rank, G1 EWC anchor after rollback, frozen and Chow-Liu baselines."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from controltower.data.payments import OTHER, encode, inject_anomalies, select_top_departments
from controltower.feedback import AnalystFeedback
from controltower.governance import CanaryGovernor
from controltower.stream_baselines import chowliu_scores, discrete_fields, retrain_window
from controltower.training.loop import build_model, make_persistent_optimizer, train_experience
from test_pipeline import CFG, fake_payments
from test_stream_baselines import cfgs, city, rp  # noqa: F401  (fixture)


def test_label_free_cap():
    df, depts = select_top_departments(fake_payments(), 4)
    df = inject_anomalies(df, CFG, np.random.default_rng(0))
    cfg = CFG | {"max_vocab": 5}
    anom = df["group_key"].isin([1000, 2000]).to_numpy()
    for label_free in (False, True):
        data = encode(df, cfg, depts, label_free=label_free)
        j = list(cfg["categorical"]).index(next(c for c in cfg["categorical"]
                                                 if df[c].astype(str).nunique() > 5))
        vocab = data.vocab[data.cat_names[j]]
        anom_values = set(df.loc[anom, data.cat_names[j]].astype(str))
        kept_anomaly_only = anom_values - set(df.loc[~anom, data.cat_names[j]].astype(str))
        if label_free:   # the cap no longer looks at the labels
            assert len(vocab) <= 5 and OTHER in vocab
            assert not (kept_anomaly_only & set(vocab))
        else:            # Week 1-4 behaviour: anomaly-only values keep their own code
            assert kept_anomaly_only <= set(vocab)


def test_persistent_optimizer_and_rollback(city):
    data, exps, labels, _ = city
    _, t = cfgs()
    torch.manual_seed(0)
    model = build_model("masked", data, t)
    opt = make_persistent_optimizer(model, t)
    emb_group, rest_group = opt.param_groups
    assert emb_group["weight_decay"] == 0.0 and rest_group["weight_decay"] == t["weight_decay"]
    assert len(emb_group["params"]) == len(model.embeddings)
    rng = np.random.default_rng(0)
    train_experience(model, data, exps[0], t, rng, opt=opt)
    step1 = {k: v["step"].item() for k, v in opt.state_dict()["state"].items()}
    gov = CanaryGovernor(data, exps[0][:20], np.flatnonzero(labels == 1)[:5], {"delta": -1.0})  # always roll back
    gov.optimizer = opt
    gov.commit(model, 1)                          # first version: accepted, state saved
    train_experience(model, data, exps[1], t, rng, opt=opt)
    assert all(v["step"].item() > step1[k] for k, v in opt.state_dict()["state"].items())  # state kept
    entry = gov.commit(model, 2)
    assert entry["decision"] == "rolled_back"
    assert {k: v["step"].item() for k, v in opt.state_dict()["state"].items()} == step1  # restored with weights


def test_reason_code_rerank(city):
    data, exps, labels, _ = city
    _, t = cfgs()
    torch.manual_seed(0)
    model = build_model("masked", data, t)
    train_experience(model, data, exps[0], t, np.random.default_rng(0))
    fb = AnalystFeedback(data, labels, {"rerank": "reason_code", "budget": 0.2, "k": 3})
    idx = exps[1]
    from controltower.training.loop import score_records
    s = score_records(model, data, idx)
    same, st = fb.rerank(model, idx, s)
    assert np.array_equal(same, s) and st["n_near_confirmed"] == 0   # nothing confirmed yet
    fb.review(model, idx, s)
    assert fb.confirmed_keys
    s2, st2 = fb.rerank(model, idx, s)
    near = st2["_near"]
    assert near.any() and np.allclose(s2[near], 0.5 * s[near]) and np.array_equal(s2[~near], s[~near])
    # every discounted record shares its exact top-3 key with a confirmed-normal alert
    pf = score_records(model, data, idx, per_field=True)
    keys = fb._keys(idx, pf)
    assert all(keys[i] in fb.confirmed_keys for i in np.flatnonzero(near))
    with pytest.raises(ValueError):
        AnalystFeedback(data, labels, {"rerank": "bogus"})


def test_chowliu_and_frozen():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 5, 2000)
    codes = np.column_stack([a, a, rng.integers(0, 3, 2000)])        # field 1 copies field 0
    cards = [5, 5, 3]
    fit, ev = np.arange(1500), np.arange(1500, 2000)
    s = chowliu_scores(codes, cards, fit, ev)
    broken = codes.copy()
    broken[1500:, 1] = (broken[1500:, 0] + 1) % 5                       # pair never seen together
    s_b = chowliu_scores(broken, cards, fit, ev)
    assert np.all(s_b > s) and np.isfinite(s_b).all()
    assert [e for e in range(10) if retrain_window("frozen", e) is not None] == [0]


def test_discrete_fields(city):
    data, exps, _, _ = city
    codes, cards = discrete_fields(data, exps[0])
    assert codes.shape == (len(data), data.cat.shape[1] + data.num.shape[1])
    assert all(codes[:, j].max() < cards[j] for j in range(codes.shape[1]))


@pytest.mark.parametrize("regime,variant", [("chowliu", "off"), ("frozen", "off"), ("continual", "full")])
def test_clean_test_runs(city, tmp_path, regime, variant):
    p, t = cfgs()
    rp.apply_overrides(p, t, ["train.optimizer=adamw_persistent", "feedback.rerank=reason_code",
                              "strategy.ewc=true", "strategy.ewc_anchor_after_canary=true"])
    rows, audit = rp.run_seed("synthetic", variant, 0, p, t, tmp_path, "", loaded=city, log=lambda m: None,
                              regime=regime, run_name=f"t_{regime}")
    df = pd.DataFrame(rows)
    scored = df[df["n_fraud"] > 0]
    assert len(df) == len(city[1]) and scored["auprc"].between(0, 1).all()
    if regime == "frozen":
        assert list(df.index[df["n_trained"] > 0]) == [0]
    if regime == "continual":
        assert audit["config"]["train"]["optimizer"] == "adamw_persistent"
        assert audit["config"]["pipeline"]["feedback"]["rerank"] == "reason_code"


def test_clean_test_defaults_unchanged():
    p, t = cfgs()
    assert t["optimizer"] == "adam" and p["feedback"]["rerank"] == "eps_ball"
    assert p["data"] == {"seed_injection": False, "label_free_cap": False}
    assert p["strategy"]["ewc_anchor_after_canary"] is False
