"""Test 2 (docs/design/test2_prereg.md, changelog #63): [UNK] rare-value prior, model-seed control, score fusion."""
import copy

import numpy as np
import pandas as pd
import pytest
import torch

from controltower.fusion import CountScorer, fisher, minp, rank_pvalues
from controltower.models.masked import MaskedFeatureModel
from controltower.training.loop import build_model, score_records, train_experience
from test_stream_baselines import cfgs, city, rp  # noqa: F401  (fixture)


def test_unk_off_is_the_old_model():
    torch.manual_seed(0)
    a = MaskedFeatureModel([5, 7], 1)
    torch.manual_seed(0)
    b = MaskedFeatureModel([5, 7], 1, unk_p=0.0, unk_k=0)
    assert [e.num_embeddings for e in b.embeddings] == [5, 7] and not any(n.startswith("seen_") for n, _ in b.named_buffers())
    for (n, p), (_, q) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(p, q), n


def test_unk_maps_rare_values_and_rolls_back():
    torch.manual_seed(0)
    m = MaskedFeatureModel([4, 3], 1, unk_k=2).eval()
    assert [e.num_embeddings for e in m.embeddings] == [5, 4]
    m.observe(torch.tensor([[0, 1], [0, 1], [1, 2]]))
    mapped = m._unk_inputs(torch.tensor([[0, 1], [1, 2], [3, 0]]))
    assert mapped.tolist() == [[0, 1], [4, 3], [4, 3]]       # value 1 seen once, 3 never: both [UNK] (= cardinality)
    saved = copy.deepcopy(m.state_dict())
    m.observe(torch.tensor([[3, 0]] * 5))
    assert m._unk_inputs(torch.tensor([[3, 0]])).tolist() == [[3, 0]]
    m.load_state_dict(saved)                                  # canary rollback restores the counts too
    assert m._unk_inputs(torch.tensor([[3, 0]])).tolist() == [[4, 3]]
    m.train()
    m.unk_p = 1.0
    assert (m._unk_inputs(torch.tensor([[0, 1]] * 4)) == torch.tensor([4, 3])).all()  # training dropout to [UNK]


def test_unk_trains_and_scores(city):
    data, exps, _, _ = city
    _, t = cfgs()
    t = t | {"unk_p": 0.05, "unk_k": 2}
    torch.manual_seed(0)
    model = build_model("masked", data, t)
    train_experience(model, data, exps[0], t, np.random.default_rng(0))
    seen = model.seen_0.sum().item()
    assert seen == len(exps[0])                                # each training record counted once
    s = score_records(model, data, exps[1])
    assert np.isfinite(s).all() and len(s) == len(exps[1])


def test_model_seed_offset_changes_model_not_data(city, tmp_path):
    p, t = cfgs()
    out = {}
    for off in (0, 1000):
        t2 = t | {"model_seed_offset": off}
        rows, audit = rp.run_seed("synthetic", "off", 0, p, t2, tmp_path, "", loaded=city, log=lambda m: None,
                                  regime="quarterly", scores_path=tmp_path / f"s{off}.npz", run_name=f"q{off}")
        out[off] = np.load(tmp_path / f"s{off}.npz")
    k = [f for f in out[0].files if f.endswith("_idx")]
    assert all(np.array_equal(out[0][f], out[1000][f]) for f in k)                 # same stream
    assert any(not np.allclose(out[0][f.replace("idx", "score")], out[1000][f.replace("idx", "score")]) for f in k)


def test_rank_pvalues_and_rules():
    s = np.array([3.0, 1.0, 2.0, 2.0])
    assert np.allclose(rank_pvalues(s), np.array([1, 4, 3, 3]) / 5)               # #{s_j >= s_i} / (n + 1)
    a, b = np.array([4.0, 3, 2, 1]), np.array([1.0, 2, 3, 4])
    f, m = fisher(a, b), minp(a, b)
    assert np.allclose(f, f[::-1]) and m[0] == m[3] > m[1]                        # symmetric; min-p keeps extremes
    assert np.array_equal(np.argsort(fisher(a, a)), np.argsort(-rank_pvalues(a)))   # one detector: same ranking


def test_count_scorer():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 4, 1000)
    codes = np.column_stack([a, a])                      # the two fields always agree in the fit set
    amount = rng.random(1000)
    sc = CountScorer(codes, [4, 4], amount, np.arange(900))
    codes[950, 1] = (codes[950, 0] + 1) % 4              # pair never seen together
    amount[960] = 10.0                                   # above every fitted amount
    ev = np.arange(900, 1000)
    oe, tail = sc.oe_max(ev), sc.tail(ev)
    assert oe.argmax() == 50 and tail.argmax() == 60
    assert np.isclose(tail[60], -np.log(1 / 901))


def test_test2_stats_refuses_missing(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("t2s", Path(__file__).resolve().parents[1] / "scripts" / "test2_stats.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.main(["--run-dir", str(tmp_path)]) == 1
