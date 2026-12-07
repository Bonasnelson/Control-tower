"""scripts/clean_test_stats.py on fake run files (no real results are read)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clean_test_stats", ROOT / "scripts" / "clean_test_stats.py")
cs = importlib.util.module_from_spec(spec)
sys.modules["clean_test_stats"] = cs
spec.loader.exec_module(cs)


def test_sign_flip_exact():
    assert cs.sign_flip_p(np.ones(8)) == 1 / 256              # all 8 seeds in favour: the smallest p
    assert cs.sign_flip_p(-np.ones(8)) == 1.0
    d = np.array([1.0, -1.0] * 4)
    assert 0.5 < cs.sign_flip_p(d) <= 1.0                       # mean 0: not significant


def test_holm():
    adj = cs.holm([0.01, 0.04, 0.03, 0.5])
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])            # 4*.01, max(3*.03, .04), 2*.04 -> .09, .5


def fake_runs(tmp_path, effect):
    """Every arm on every seed; arm RO gets +effect over the others, so only H1a holds."""
    rng = np.random.default_rng(0)
    for city in cs.CITIES:
        for code, arm in cs.ARMS.items():
            for seed in cs.SEEDS:
                base = 0.5 + rng.normal(0, 0.01)
                rows = [{"experience": e, "n_fraud": 20 if e >= 5 else 0, "auprc": base + (effect if code == "RO" else 0),
                         "alert_volume": 0.01, "recall_at_1pct": 0.9, "train_seconds": 60.0,
                         "canary_decision": "accepted", "labels_used_total": 10 * e} for e in range(1, 11)]
                pd.DataFrame(rows).to_csv(tmp_path / f"{city}_{arm}_s{seed}.csv", index=False)


def test_stats_end_to_end(tmp_path):
    fake_runs(tmp_path, effect=0.2)
    assert cs.main(["--run-dir", str(tmp_path)]) == 0
    out = (tmp_path / "stats.md").read_text(encoding="utf-8")
    import json
    tests = json.loads((tmp_path / "stats.json").read_text())["tests"]
    assert len(tests) == 8
    by = {(t["city"], t["hypothesis"]): t for t in tests}
    for city in cs.CITIES:
        assert by[(city, "H1a")]["supported"] and by[(city, "H1a")]["seeds_in_favour"] == 8
        assert not by[(city, "H1b")]["supported"]
        assert by[(city, "H2")]["supported"]                     # equal to P within the 0.05 margin
        assert by[(city, "H1a")]["mean_diff"] > 0.19
    assert "Primary tests" in out and "Train min w/o E10" in out


def test_missing_runs_refused(tmp_path):
    fake_runs(tmp_path, effect=0.0)
    next(tmp_path.glob("chicago_t_frozen_s1*.csv")).unlink()
    assert cs.main(["--run-dir", str(tmp_path)]) == 1
    assert not (tmp_path / "stats.md").exists()
