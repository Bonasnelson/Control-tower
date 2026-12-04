"""Ablation 2 (scoring function): re-score the saved model versions of the ``full`` runs; no training.

For each experience E_e (e >= 2) the model in effect is the version accepted at or before E_{e-1}, read from the
run's canary log (a rolled-back update means the restored version). Each scorer ranks the records of E_e:

* recon_error, field_surprisal, latent_distance, fused (controltower.scoring; fused = mean percentile rank of the
  first three, changelog #45);
* isolation_forest (model-free, the same features and 50,000-record fit cap as the ``iforest`` baseline).

The reference / fit set is every record of E_1..E_{e-1} (canary hold-out excluded, as in the run). The experiences and
the canary are rebuilt exactly as ``scripts/run_pipeline.py`` builds them for the same seed; as a check, the
field-surprisal AUPRC must equal the run's ``raw_auprc`` (the score before the M4 re-rank).

    python scripts/run_scoring_ablation.py --dataset chicago --seeds 0 1 2 --run-dir results/final
Output: <run-dir>/scoring_<dataset>_<name>_s<seed>.csv (one row per experience x scorer).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from controltower.data.elliptic_adapter import evaluate_labelled
from controltower.governance import build_canary
from controltower.scoring import fused
from controltower.stream_baselines import alert_volume, iforest_scores
from controltower.training.loop import build_model

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
_spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts" / "run_pipeline.py")
rp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rp)
SCORERS = ("recon_error", "field_surprisal", "latent_distance", "fused", "isolation_forest")


def model_in_effect(canary_log: list[dict]) -> dict[int, str]:
    """{scored experience (1-based, >= 2): version file stem} from the run's canary log."""
    out, current = {}, None
    for entry in sorted(canary_log, key=lambda r: r["experience"]):
        current = entry["version"] if entry["decision"] == "accepted" else entry["restored_version"]
        out[entry["experience"] + 1] = current
    return out


def rescore(audit: dict, version_dir: Path, pcfg: dict, root: Path = ROOT, elliptic_root: Path | None = None,
            loaded: tuple | None = None, log=print, threads: int = 1) -> pd.DataFrame:
    dataset, seed = audit["dataset"], int(audit["seed"])
    data, exps, labels, _ = loaded if loaded is not None else rp.load_dataset(dataset, pcfg, seed, root, elliptic_root)
    ccfg = audit["config"]["pipeline"]["canary"]
    _, _, exps, _ = build_canary(exps, labels, ccfg["n_good"], ccfg["max_bad"], np.random.default_rng(seed))
    tcfg = audit["config"]["train"]
    budget = pcfg.get("evaluation", {}).get("alert_budget", 0.01)
    recall = pcfg.get("evaluation", {}).get("equal_recall", 0.8)
    versions = model_in_effect(audit["canary_log"])
    model = build_model(pcfg["model"], data, tcfg)
    model.eval()
    rows = []
    for e in range(1, len(exps)):
        x = e + 1  # 1-based experience being scored
        idx, ref = exps[e], np.concatenate(exps[:e])
        model.load_state_dict(torch.load(version_dir / f"{versions[x]}.pt", map_location="cpu"))
        t0 = time.perf_counter()
        f, parts = fused(model, data, ref, idx, seed=seed, return_parts=True)
        scores = {**parts, "fused": f, "isolation_forest": iforest_scores(data, ref, idx, seed=seed, threads=threads)}
        secs = time.perf_counter() - t0
        for name in SCORERS:
            ev = evaluate_labelled(np.asarray(scores[name], dtype=np.float64), labels[idx], budget)
            rows.append({"dataset": dataset, "name": audit["name"], "seed": seed, "experience": x,
                         "model_version": versions[x], "scorer": name, "n": int(len(idx)),
                         "n_fraud": int((labels[idx] == 1).sum()), "auprc": ev["auprc"],
                         "recall_at_1pct": ev["recall_at_1pct"],
                         "alert_volume": alert_volume(scores[name], labels[idx], recall)})
        log(f"[{audit['run']}] E{x} ({versions[x]}): " + " ".join(
            f"{r['scorer']}={r['auprc']:.3f}" for r in rows[-len(SCORERS):]) + f" ({secs:.0f}s)")
    return pd.DataFrame(rows)


def check_against_run(df: pd.DataFrame, run_csv: Path, tol: float = 1e-6) -> float:
    """Largest |field-surprisal AUPRC - the run's raw_auprc| over the scored experiences."""
    run = pd.read_csv(run_csv).set_index("experience")["raw_auprc"]
    mine = df[df["scorer"] == "field_surprisal"].set_index("experience")["auprc"]
    both = pd.concat([mine, run], axis=1, keys=["mine", "run"]).dropna()
    return float((both["mine"] - both["run"]).abs().max()) if len(both) else float("nan")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=rp.DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--name", default="full", help="run name whose versions are re-scored")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "final")
    ap.add_argument("--elliptic-root", type=Path, default=None)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    pcfg = rp.load_yaml(ROOT / "configs" / "pipeline.yaml")
    for seed in a.seeds:
        stem = a.run_dir / f"{a.dataset}_{a.name}_s{seed}"
        audit = json.loads(Path(f"{stem}_audit.json").read_text(encoding="utf-8"))
        df = rescore(audit, a.run_dir / "versions", pcfg, ROOT, a.elliptic_root,
                     log=lambda m: print(m, flush=True), threads=a.threads)
        gap = check_against_run(df, Path(f"{stem}.csv"))
        print(f"check: max |field_surprisal AUPRC - run raw_auprc| = {gap:.2e}", flush=True)
        if not gap <= 1e-4:
            print("ERROR: the re-scored model does not reproduce the run; nothing written", file=sys.stderr)
            return 1
        out = a.run_dir / f"scoring_{a.dataset}_{a.name}_s{seed}.csv"
        df.to_csv(out, index=False)
        print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
