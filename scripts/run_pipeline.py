"""End-to-end run of the five modules (M1-M5) on Philadelphia, Chicago or Elliptic.

Predict-then-learn over 10 experiences. For every experience E_e (e >= 2):

1. M1   score E_e with the current model (field surprisal), before training on it;
2. M4   re-rank the scores near records the analyst already confirmed as normal, then send the top 1%
        alerts (with top-3 reason codes) to the simulated analyst; verdicts act from E_{e+1} on;
3. M3   the drift gate decides which records of E_e the model may learn from;
4. M1/M2 fine-tune on the gated records plus the replay memory (random buffer + confirmed normals);
5. M5   canary test: accept the new version or roll back to the last accepted one.

    python scripts/run_pipeline.py --dataset philadelphia --seeds 0 1 2
    python scripts/run_pipeline.py --dataset elliptic --seeds 0 --variant off
    python scripts/run_pipeline.py --dataset chicago --quick            # 2 epochs, smoke run

Settings: configs/pipeline.yaml (modules, variants) and configs/train.yaml (model, training).
Outputs, one set per (dataset, variant, seed) so seeds can run in parallel:
* results/pipeline/<dataset>_<variant>[_quick]_s<seed>.csv: one row per experience
* results/pipeline/<dataset>_<variant>[_quick]_s<seed>_audit.json: gate reports, analyst reviews
  with reason codes, canary decisions (the model-card style audit log)
* results/pipeline/versions/*.pt: accepted model versions (gitignored)
* results/logs/pipeline_runs.md: one line per run (command, git commit, start/end time)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from controltower.data.elliptic_adapter import evaluate_labelled, to_tabular
from controltower.data.payments import build_experiences, load_or_prepare, load_yaml
from controltower.drift import DriftGate
from controltower.feedback import AnalystFeedback
from controltower.governance import CanaryGovernor, build_canary
from controltower.training.loop import build_model, score_records, set_seed, train_experience
from controltower.training.strategies import EWC, ReplayBuffer, combine_hooks

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))  # silences a joblib core-count warning
DATASETS = ("philadelphia", "chicago", "elliptic")


def load_dataset(name: str, pcfg: dict, seed: int, root: Path = ROOT, elliptic_root: Path | None = None):
    """Returns (data, experiences, labels, info). Labels: 1 fraud, 0 normal, -1 unknown (evaluation,
    simulated analyst and canary only; training never sees them)."""
    if name == "elliptic":
        from controltower.data.elliptic import SHUTDOWN_STEP, load_elliptic_cached, time_step_experiences
        d = load_elliptic_cached(elliptic_root or root / "data" / "elliptic", root / "data" / "processed" / "elliptic.npz")
        steps = pcfg["elliptic"]["steps_per_experience"]
        exps = [e for e in time_step_experiences(d, steps, int(d.time_step.min()), int(d.time_step.max())) if len(e)]
        data = to_tabular(d, exps[0])
        info = {"steps": [f"{int(d.time_step[e].min())}-{int(d.time_step[e].max())}" for e in exps],
                "shutdown_step": SHUTDOWN_STEP}
        return data, exps, np.asarray(d.y, dtype=np.int64), info
    data = load_or_prepare(name, root, seed=0)
    scen = load_yaml(root / "configs" / "scenarios" / f"{pcfg['city_scenario']}.yaml")
    exps = build_experiences(data, scen, np.random.default_rng(seed))
    return data, exps, (data.group >= 1000).astype(np.int64), {"scenario": pcfg["city_scenario"]}


def git_commit() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except OSError:
        return "unknown"


def run_seed(dataset: str, variant: str, seed: int, pcfg: dict, tcfg: dict, out_dir: Path, tag: str,
             root: Path = ROOT, elliptic_root: Path | None = None, log=print,
             loaded: tuple | None = None) -> tuple[list[dict], dict]:
    """One seed. ``loaded``: optional ``(data, experiences, labels, info)`` instead of loading
    ``dataset`` from disk (used by the tests)."""
    v = pcfg["variants"][variant]
    data, exps, labels, info = loaded if loaded is not None else load_dataset(dataset, pcfg, seed, root, elliptic_root)
    set_seed(seed)
    rng = np.random.default_rng(seed)
    ccfg = dict(pcfg["canary"]) | {"enabled": v["rollback"], "calibrate": v["calibrate"]}
    good, bad, exps, canary_source = build_canary(exps, labels, ccfg["n_good"], ccfg["max_bad"],
                                                  np.random.default_rng(seed))
    model = build_model(pcfg["model"], data, tcfg)
    buf = ReplayBuffer(data, tcfg["buffer_size"], pcfg["strategy"]["replay_rule"], seed=seed,
                       max_candidates=tcfg.get("buffer_candidates", 5000))
    parts = [buf]
    if pcfg["strategy"].get("ewc"):
        parts.append(EWC(data, tcfg["ewc_lambda"], n_samples=tcfg.get("ewc_samples", 2048), seed=seed))
    fb = AnalystFeedback(data, labels, pcfg["feedback"], seed=seed) if v["feedback"] else None
    if fb is not None:
        parts.append(fb)  # confirmed normals join the replayed data
    hooks = combine_hooks(*parts)
    gate = DriftGate(data, pcfg["gate"], reference=buf.replay_indices, labels=labels, seed=seed) if v["gate"] else None
    run_id = f"{dataset}_{variant}{tag}_s{seed}"
    gov = CanaryGovernor(data, good, bad, ccfg, version_dir=out_dir / "versions", run_id=run_id)
    budget = pcfg["feedback"]["budget"]
    rows, reviews, t0 = [], [], time.perf_counter()
    log(f"[{run_id}] {len(data):,} records, {len(exps)} experiences, canary {len(good)} good / {len(bad)} bad "
        f"({canary_source}), modules {v}")
    for e, idx in enumerate(exps):
        row = {"dataset": dataset, "variant": variant, "seed": seed, "experience": e + 1, "n": int(len(idx)),
               "n_fraud": int((labels[idx] == 1).sum())}
        if "steps" in info:
            row["steps"] = info["steps"][e]
        if e > 0:  # predict before learning
            s = score_records(model, data, idx)
            row.update({f"raw_{k}": val for k, val in evaluate_labelled(s, labels[idx], budget).items()
                        if k in ("auprc", "recall_at_1pct")})
            s_final, near = s, None
            if fb is not None:
                s_final, st = fb.rerank(model, idx, s)
                near = st.pop("_near")
                row.update(st)
            ev = evaluate_labelled(s_final, labels[idx], budget)
            row.update(auprc=ev["auprc"], recall_at_1pct=ev["recall_at_1pct"])
            if fb is not None:
                rv = fb.review(model, idx, s_final, near=near)
                reviews.append({"experience": e + 1, **rv})
                row.update({k: val for k, val in rv.items() if k != "alerts"})
        if gate is not None:
            keep, rep = gate.assess(model, e, idx, new_scores=s if e > 0 else None)
            row.update({f"gate_{k}": val for k, val in rep.as_dict().items() if k != "experience"})
        else:
            keep = idx
        row["n_trained"] = int(len(keep))
        losses = train_experience(model, data, keep, tcfg, rng, hooks)
        row["final_train_loss"] = losses[-1]
        entry = gov.commit(model, e + 1, extra={"gate": row.get("gate_decision")})
        row.update(canary_recall=entry["validation"]["canary_recall"], canary_fpr=entry["validation"]["canary_fpr"],
                   canary_threshold=entry["validation"]["threshold"], canary_decision=entry["decision"],
                   canary_recall_after=entry["canary_recall_after"], seconds=round(time.perf_counter() - t0, 1))
        rows.append(row)
        log(f"[{run_id}] E{e + 1}: n={row['n']} fraud={row['n_fraud']} AUPRC={row.get('auprc', float('nan')):.3f} "
            f"R@1%={row.get('recall_at_1pct', float('nan')):.2f} gate={row.get('gate_decision', '-')} "
            f"trained={row['n_trained']} canary={row['canary_recall']:.2f} {entry['decision']} ({row['seconds']:.0f}s)")
    audit = {"run": run_id, "dataset": dataset, "variant": variant, "seed": seed, "modules": v, "info": info,
             "canary": {"good": int(len(good)), "bad": int(len(bad)), "bad_source": canary_source},
             "config": {"pipeline": {k: pcfg[k] for k in ("gate", "feedback", "canary", "strategy")},
                        "train": tcfg},
             "gate_reports": gate.report_rows() if gate else [], "analyst_reviews": reviews, "canary_log": gov.log}
    return rows, audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--variant", default="full")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true", help="2 epochs; outputs get a _quick suffix")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "pipeline")
    ap.add_argument("--root", type=Path, default=ROOT, help="project root holding data/ and configs/")
    ap.add_argument("--elliptic-root", type=Path, default=None)
    ap.add_argument("--no-run-log", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    pcfg = load_yaml(ROOT / "configs" / "pipeline.yaml")
    if a.variant not in pcfg["variants"]:
        ap.error(f"--variant must be one of {list(pcfg['variants'])}")
    tcfg = copy.deepcopy(load_yaml(ROOT / "configs" / "train.yaml")[pcfg["model"]])
    if a.quick:
        a.epochs = a.epochs or 2
    if a.epochs is not None:
        tcfg["epochs"] = a.epochs
    tag = "_quick" if a.quick else ""
    a.out_dir.mkdir(parents=True, exist_ok=True)
    commit, start = git_commit(), time.strftime("%Y-%m-%d %H:%M:%S")
    for seed in a.seeds:
        rows, audit = run_seed(a.dataset, a.variant, seed, pcfg, tcfg, a.out_dir, tag, a.root, a.elliptic_root,
                               log=lambda m: print(m, flush=True))
        audit.update(commit=commit, command=" ".join([Path(sys.argv[0]).name] + (argv or sys.argv[1:])))
        stem = a.out_dir / f"{a.dataset}_{a.variant}{tag}_s{seed}"
        pd.DataFrame(rows).to_csv(f"{stem}.csv", index=False)
        Path(f"{stem}_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf-8")
        print(f"wrote {stem}.csv", flush=True)
    if not a.no_run_log:
        log = ROOT / "results" / "logs" / "pipeline_runs.md"
        log.parent.mkdir(parents=True, exist_ok=True)
        if not log.exists():
            log.write_text("# Pipeline runs (scripts/run_pipeline.py)\n\n| start | end | commit | command |\n"
                           "|---|---|---|---|\n", encoding="utf-8")
        cmd = "python scripts/run_pipeline.py " + " ".join(argv if argv is not None else sys.argv[1:])
        with log.open("a", encoding="utf-8") as f:
            f.write(f"| {start} | {time.strftime('%Y-%m-%d %H:%M:%S')} | {commit} | `{cmd}` |\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
