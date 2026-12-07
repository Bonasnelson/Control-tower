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
    # Week 4 (docs/design/week4_runs.md): baselines and ablations, outputs in results/final/
    python scripts/run_pipeline.py --dataset chicago --variant off --regime quarterly --name quarterly --out-dir results/final
    python scripts/run_pipeline.py --dataset chicago --set train.mask_ratio=0.15 --name mask015 --out-dir results/final

--regime: continual (default) or a baseline (sel, jel, quarterly, window, iforest, xgboost; see
controltower.stream_baselines). --set SECTION.KEY=VALUE overrides configs (train.* = configs/train.yaml).
--name sets the output name (default: the variant). Each row also has the alert volume at equal recall
(configs/pipeline.yaml evaluation.equal_recall) and the scores are saved to <out-dir>/scores/<name>.npz.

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
import yaml

from controltower.data.elliptic_adapter import evaluate_labelled, to_tabular
from controltower.data.payments import build_experiences, load_or_prepare, load_yaml
from controltower.drift import DriftGate
from controltower.feedback import AnalystFeedback
from controltower.governance import CanaryGovernor, build_canary
from controltower.training.loop import build_model, make_persistent_optimizer, score_records, set_seed, train_experience
from controltower.stream_baselines import (FRESH, MODEL_FREE, REGIMES, alert_volume, chowliu_scores, discrete_fields,
                                          iforest_scores, retrain_window, xgboost_scores)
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
    dcfg = pcfg.get("data", {})  # clean test (#61): injection seeded per run, label-free vocabulary cap
    data = load_or_prepare(name, root, seed=seed if dcfg.get("seed_injection") else 0,
                           label_free=bool(dcfg.get("label_free_cap")))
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
             loaded: tuple | None = None, regime: str = "continual", scores_path: Path | None = None,
             threads: int = 1, run_name: str | None = None) -> tuple[list[dict], dict]:
    """One seed. ``loaded``: optional ``(data, experiences, labels, info)`` instead of loading
    ``dataset`` from disk (used by the tests). ``regime``: ``continual`` (our pipeline) or a baseline of
    :mod:`controltower.stream_baselines`. ``scores_path``: optional ``.npz`` for the per-experience scores."""
    if regime not in REGIMES:
        raise ValueError(f"regime must be one of {REGIMES}")
    v = pcfg["variants"][variant]
    if regime != "continual" and (v["gate"] or v["feedback"] or v["rollback"]):
        raise ValueError("baseline regimes run with the modules off (use --variant off)")
    data, exps, labels, info = loaded if loaded is not None else load_dataset(dataset, pcfg, seed, root, elliptic_root)
    ms = seed + int(tcfg.get("model_seed_offset", 0))  # test 2 control: other model seed, same data and canary
    set_seed(ms)
    rng = np.random.default_rng(ms)
    ccfg = dict(pcfg["canary"]) | {"enabled": v["rollback"], "calibrate": v["calibrate"]}
    good, bad, exps, canary_source = build_canary(exps, labels, ccfg["n_good"], ccfg["max_bad"],
                                                  np.random.default_rng(seed))
    neural = regime not in MODEL_FREE
    model = build_model(pcfg["model"], data, tcfg) if neural else None
    rule = pcfg["strategy"].get("replay_rule") or "none"
    buf = None
    parts = []
    if regime == "continual" and rule != "none":
        buf = ReplayBuffer(data, tcfg["buffer_size"], rule, seed=seed,
                           max_candidates=tcfg.get("buffer_candidates", 5000),
                           filter_q=tcfg.get("buffer_filter_q", 0.05))
        parts.append(buf)
    ewc = None
    if regime == "continual" and pcfg["strategy"].get("ewc"):
        ewc = EWC(data, tcfg["ewc_lambda"], n_samples=tcfg.get("ewc_samples", 2048), seed=seed)
        parts.append(ewc)
    fb = AnalystFeedback(data, labels, pcfg["feedback"], seed=seed) if v["feedback"] else None
    if fb is not None:
        parts.append(fb)  # confirmed normals join the replayed data
    hooks = combine_hooks(*parts) if parts else None
    gate = (DriftGate(data, pcfg["gate"], reference=buf.replay_indices if buf else None, labels=labels, seed=seed)
            if v["gate"] else None)
    run_id = f"{dataset}_{run_name or variant}{tag}_s{seed}"
    gov = CanaryGovernor(data, good, bad, ccfg, version_dir=out_dir / "versions", run_id=run_id) if neural else None
    opt = None  # O1 (clean test): one AdamW per run, kept across experiences and rolled back with the weights
    if regime == "continual" and tcfg.get("optimizer", "adam") == "adamw_persistent":
        opt = make_persistent_optimizer(model, tcfg)
        if gov is not None:
            gov.optimizer = opt
    elif tcfg.get("optimizer", "adam") not in ("adam", "adamw_persistent"):
        raise ValueError(f"train.optimizer must be adam or adamw_persistent, got {tcfg['optimizer']!r}")
    anchor_after_canary = bool(pcfg["strategy"].get("ewc_anchor_after_canary"))  # G1
    codes = cards = None
    if regime == "chowliu":
        codes, cards = discrete_fields(data, exps[0])
    budget = pcfg.get("evaluation", {}).get("alert_budget", 0.01)  # metric budget; M4 uses feedback.budget
    recall_target = pcfg.get("evaluation", {}).get("equal_recall", 0.8)
    rows, reviews, saved, t0 = [], [], {}, time.perf_counter()
    log(f"[{run_id}] {len(data):,} records, {len(exps)} experiences, canary {len(good)} good / {len(bad)} bad "
        f"({canary_source}), regime {regime}, replay {rule}, ewc {bool(pcfg['strategy'].get('ewc'))}, modules {v}")
    for e, idx in enumerate(exps):
        row = {"dataset": dataset, "variant": variant, "name": run_name or variant, "regime": regime, "seed": seed,
               "experience": e + 1, "n": int(len(idx)), "n_fraud": int((labels[idx] == 1).sum())}
        if "steps" in info:
            row["steps"] = info["steps"][e]
        s = None
        if e > 0:  # predict before learning
            past = np.concatenate(exps[:e])
            if regime == "iforest":
                s = iforest_scores(data, past, idx, seed=seed, threads=threads)
            elif regime == "xgboost":
                s, row["xgb_labelled"] = xgboost_scores(data, labels, past, idx, seed=seed, threads=threads)
            elif regime == "chowliu":
                s = chowliu_scores(codes, cards, past, idx)
            else:
                s = score_records(model, data, idx)
            row.update({f"raw_{k}": val for k, val in evaluate_labelled(s, labels[idx], budget).items()
                        if k in ("auprc", "recall_at_1pct")})
            s_final, near = s, None
            if fb is not None:
                s_final, st = fb.rerank(model, idx, s)
                near = st.pop("_near")
                row.update(st)
            ev = evaluate_labelled(s_final, labels[idx], budget)
            row.update(auprc=ev["auprc"], recall_at_1pct=ev["recall_at_1pct"],
                       alert_volume=alert_volume(s_final, labels[idx], recall_target),
                       n_alerts=max(1, int(np.ceil(budget * len(idx)))),
                       false_alerts_budget=int((labels[idx][np.argsort(-np.asarray(s_final), kind="stable")[
                           :max(1, int(np.ceil(budget * len(idx))))]] == 0).sum()))
            saved[f"E{e + 1}_idx"], saved[f"E{e + 1}_score"] = idx, np.asarray(s_final, dtype=np.float32)
            if fb is not None:
                rv = fb.review(model, idx, s_final, near=near)
                reviews.append({"experience": e + 1, **rv})
                row.update({k: val for k, val in rv.items() if k != "alerts"})
        if gate is not None:
            keep, rep = gate.assess(model, e, idx, new_scores=s)
            row.update({f"gate_{k}": val for k, val in rep.as_dict().items() if k != "experience"})
        else:
            keep = idx
        row["n_trained"] = int(len(keep))
        t_train = time.perf_counter()
        if regime == "continual":
            row["final_train_loss"] = train_experience(model, data, keep, tcfg, rng, hooks, opt=opt)[-1]
        elif regime in FRESH and (win := retrain_window(regime, e)) is not None:
            torch.manual_seed(ms * 1000 + e)
            model = build_model(pcfg["model"], data, tcfg)
            train_idx = np.concatenate([exps[k] for k in win])
            row["n_trained"] = int(len(train_idx))
            row["final_train_loss"] = train_experience(model, data, train_idx, tcfg, rng)[-1]
        else:
            row["n_trained"] = 0
        row["train_seconds"] = round(time.perf_counter() - t_train, 1)
        if gov is not None:
            entry = gov.commit(model, e + 1, extra={"gate": row.get("gate_decision")})
            row.update(canary_recall=entry["validation"]["canary_recall"], canary_fpr=entry["validation"]["canary_fpr"],
                       canary_threshold=entry["validation"]["threshold"], canary_decision=entry["decision"],
                       canary_recall_after=entry["canary_recall_after"])
            dec = entry["decision"]
            if dec == "rolled_back" and ewc is not None and anchor_after_canary and ewc.anchor is not None:
                ewc.anchor = {n: p.detach().clone() for n, p in model.named_parameters() if n in ewc.anchor}
        else:
            row.update(canary_decision="n/a")
            dec = "n/a"
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        log(f"[{run_id}] E{e + 1}: n={row['n']} fraud={row['n_fraud']} AUPRC={row.get('auprc', float('nan')):.3f} "
            f"R@1%={row.get('recall_at_1pct', float('nan')):.2f} gate={row.get('gate_decision', '-')} "
            f"trained={row['n_trained']} canary={row.get('canary_recall', float('nan')):.2f} {dec} ({row['seconds']:.0f}s)")
    if scores_path is not None and saved:
        scores_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(scores_path, labels_note=np.array("labels: results are joined with the dataset"),
                            **saved)
    mem = None
    if buf is not None:
        mem = round(tcfg["buffer_size"] * (8 * data.cat.shape[1] + 4 * data.num.shape[1]) / 2 ** 20, 4)
    audit = {"run": run_id, "dataset": dataset, "variant": variant, "name": run_name or variant, "regime": regime,
             "seed": seed, "modules": v, "info": info, "buffer_mb": mem,
             "canary": {"good": int(len(good)), "bad": int(len(bad)), "bad_source": canary_source},
             "config": {"pipeline": {k: pcfg.get(k) for k in ("gate", "feedback", "canary", "strategy", "evaluation",
                                                              "data")},
                        "train": tcfg},
             "gate_reports": gate.report_rows() if gate else [], "analyst_reviews": reviews,
             "canary_log": gov.log if gov else []}
    return rows, audit


def apply_overrides(pcfg: dict, tcfg: dict, sets: list[str]) -> None:
    """``section.key=value`` (value parsed as YAML); section ``train`` edits configs/train.yaml's model block,
    any other section edits configs/pipeline.yaml."""
    for item in sets:
        key, _, val = item.partition("=")
        section, _, name = key.partition(".")
        if not name or not _:
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        target = tcfg if section == "train" else pcfg.setdefault(section, {})
        target[name] = yaml.safe_load(val)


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
    ap.add_argument("--regime", default="continual", choices=REGIMES,
                    help="continual (our pipeline) or a baseline of controltower.stream_baselines")
    ap.add_argument("--name", default=None, help="output name (default: the variant), e.g. sft, quarterly, ewc1e3")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override a config value, e.g. train.mask_ratio=0.15 or strategy.replay_rule=none")
    ap.add_argument("--no-scores", action="store_true", help="do not save per-experience scores (.npz)")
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
    apply_overrides(pcfg, tcfg, a.sets)
    tag = "_quick" if a.quick else ""
    name = a.name or a.variant
    a.out_dir.mkdir(parents=True, exist_ok=True)
    commit, start = git_commit(), time.strftime("%Y-%m-%d %H:%M:%S")
    for seed in a.seeds:
        stem = a.out_dir / f"{a.dataset}_{name}{tag}_s{seed}"
        rows, audit = run_seed(a.dataset, a.variant, seed, pcfg, tcfg, a.out_dir, tag, a.root, a.elliptic_root,
                               log=lambda m: print(m, flush=True), regime=a.regime, threads=a.threads,
                               scores_path=None if a.no_scores else a.out_dir / "scores" / f"{stem.name}.npz",
                               run_name=name)
        audit.update(commit=commit, command=" ".join([Path(sys.argv[0]).name] + (argv or sys.argv[1:])),
                     overrides=a.sets)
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
