"""scripts/make_tables.py on hand-made run files: every printed number is the mean ± std of the files."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
mt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mt)


def fake_run(path: Path, auprc: list[float], av: list[float], rollbacks: int = 0, regime_free: bool = False):
    rows = [{"experience": 1, "n": 100, "n_fraud": 0, "canary_recall": 0.9,
             "canary_decision": "n/a" if regime_free else "accepted", "train_seconds": 60.0, "gate_n_excluded": 0}]
    for e, (a, v) in enumerate(zip(auprc, av), start=2):
        rows.append({"experience": e, "n": 100, "n_fraud": 2, "auprc": a, "recall_at_1pct": 0.5, "alert_volume": v,
                     "false_alerts_budget": 1, "canary_recall": 0.8,
                     "canary_decision": "n/a" if regime_free else ("rolled_back" if e - 2 < rollbacks else "accepted"),
                     "train_seconds": 60.0, "gate_n_excluded": 3})
    rows.append({"experience": len(rows) + 1, "n": 100, "n_fraud": 0, "auprc": np.nan, "canary_recall": 0.8,
                 "canary_decision": "accepted", "train_seconds": 60.0})  # no fraud: not averaged
    pd.DataFrame(rows).to_csv(path, index=False)
    Path(str(path)[:-4] + "_audit.json").write_text(json.dumps({"buffer_mb": 0.1}), encoding="utf-8")


def test_tables_match_files(tmp_path):
    run = tmp_path / "runs"
    run.mkdir()
    fake_run(run / "chicago_full_s0.csv", [0.8, 0.6], [0.1, 0.3], rollbacks=1)
    fake_run(run / "chicago_full_s1.csv", [0.6, 0.6], [0.2, 0.2])
    fake_run(run / "chicago_quarterly_s0.csv", [0.4, 0.4], [0.5, 0.5])
    fake_run(run / "chicago_quarterly_s1.csv", [0.2, 0.4], [0.3, 0.5])
    fake_run(run / "chicago_full_quick_s0.csv", [0.0, 0.0], [1.0, 1.0])  # quick runs are ignored
    n = mt.build(run, tmp_path / "report", tmp_path / "tables", figures=True,
                 chance={"chicago": {"auprc": 0.0034, "alert_volume": 0.8}})
    full = next(r for r in n["aggregate"] if r["name"] == "full")
    assert np.isclose(full["auprc_mean"], np.mean([0.7, 0.6])) and np.isclose(full["auprc_std"], np.std([0.7, 0.6], ddof=1))
    assert np.isclose(full["alert_volume_mean"], 0.2) and full["rollbacks_mean"] == 0.5 and full["n_seeds"] == 2
    assert np.isclose(full["train_min_mean"], 4.0) and np.isclose(full["excluded_mean"], 6.0)
    h = n["hypothesis"]["chicago/quarterly"]
    assert h["n"] == 2 and np.isclose(h["diff_mean"], np.mean([0.2 - 0.5, 0.2 - 0.4])) and h["full_lower"] == 2
    main_md = (tmp_path / "tables" / "main.md").read_text(encoding="utf-8")
    assert "0.65 ± 0.07" in main_md and "20.0 ± 0.0" in main_md and "0.003" in main_md
    assert "| – | – | 0.003 | 80.0 | – | – |" in main_md  # no runs: printed as missing, not filled in
    tex = (tmp_path / "report" / "tables" / "main.tex").read_text(encoding="utf-8")
    assert r"\label{tab:main}" in tex and r"$0.65 \pm 0.07$" in tex
    for name in ("stream", "main", "secondary", "cost", "hypothesis", "ablations", "scoring"):
        assert (tmp_path / "report" / "tables" / f"{name}.tex").exists()
    assert (tmp_path / "report" / "figures" / "auprc_per_experience.pdf").stat().st_size > 1000
