"""Week 4 run queue (docs/design/week4_runs.md): every final run, in priority order, N processes in parallel.

One job = one (dataset, name, seed) call of scripts/run_pipeline.py (or run_scoring_ablation.py for ablation 2),
written to results/final/. A job whose output CSV exists is skipped, so a stopped queue resumes where it stopped.
A job only starts once the files it needs exist (ablation 2 needs the ``full`` run of the same seed).

    python scripts/run_queue.py --list                     # print the jobs and their status
    python scripts/run_queue.py --workers 4 --threads 3    # run everything still missing
    python scripts/run_queue.py --groups A1 A2 --workers 4 # only some groups
Logs: results/logs/final/<job>.log; queue events: results/logs/final/queue.log.
Each start writes results/final/code_manifest_<time>.json: the git commit and the SHA-256 of every file in src/,
scripts/ and configs/, so runs made from uncommitted code can be matched to the commit that holds it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "final"
LOGS = ROOT / "results" / "logs" / "final"
CITIES = ("philadelphia", "chicago")
ALL = CITIES + ("elliptic",)
MAIN_SEEDS = (0, 1, 2, 3, 4)
ABL_SEEDS = (0, 1, 2)


@dataclass
class Job:
    group: str
    dataset: str
    name: str
    seed: int
    args: list[str]
    script: str = "run_pipeline.py"
    requires: list[Path] = field(default_factory=list)
    out: Path = OUT

    @property
    def key(self) -> str:
        return f"{self.dataset}_{self.name}_s{self.seed}"

    @property
    def output(self) -> Path:
        if self.script == "run_scoring_ablation.py":
            return self.out / f"scoring_{self.dataset}_full_s{self.seed}.csv"
        return self.out / f"{self.key}.csv"

    def command(self, threads: int) -> list[str]:
        base = [sys.executable, str(ROOT / "scripts" / self.script), "--dataset", self.dataset,
                "--seeds", str(self.seed), "--threads", str(threads)]
        if self.script == "run_scoring_ablation.py":
            return base + ["--run-dir", str(self.out)] + self.args
        return base + ["--name", self.name, "--out-dir", str(self.out)] + self.args


# name -> run_pipeline.py arguments
CONTINUAL = {
    "full": ["--variant", "full"],
    "replay": ["--variant", "off"],
    "sft": ["--variant", "off", "--set", "strategy.replay_rule=none"],
    "ewc": ["--variant", "off", "--set", "strategy.replay_rule=none", "--set", "strategy.ewc=true"],
    "ewc_replay": ["--variant", "off", "--set", "strategy.ewc=true"],
}
BASELINES = ("quarterly", "window", "sel", "iforest", "xgboost", "jel")  # jel last: the most expensive
ABLATIONS = {  # (ablation number, datasets, run_pipeline arguments); the reference is ``full``
    "no_gate": (1, ALL, ["--variant", "no_gate"]),
    "fixed_threshold": (7, CITIES, ["--variant", "fixed_threshold"]),
    "no_rollback": (8, CITIES, ["--variant", "no_rollback"]),
    "no_feedback": (5, CITIES, ["--variant", "no_feedback"]),
    "fb_budget0005": (5, CITIES, ["--variant", "full", "--set", "feedback.budget=0.005"]),
    "fb_budget002": (5, CITIES, ["--variant", "full", "--set", "feedback.budget=0.02"]),
    "buf_diversity": (3, CITIES, ["--variant", "full", "--set", "strategy.replay_rule=diversity"]),
    "buf_high_error": (3, CITIES, ["--variant", "full", "--set", "strategy.replay_rule=high_error"]),
    "buf_filtered": (3, CITIES, ["--variant", "full", "--set", "strategy.replay_rule=filtered"]),
    "buf1000": (3, CITIES, ["--variant", "full", "--set", "train.buffer_size=1000"]),
    "buf4000": (3, CITIES, ["--variant", "full", "--set", "train.buffer_size=4000"]),
    "ewc1e3": (4, CITIES, ["--variant", "full", "--set", "strategy.ewc=true", "--set", "train.ewc_lambda=1000"]),
    "ewc1e4": (4, CITIES, ["--variant", "full", "--set", "strategy.ewc=true", "--set", "train.ewc_lambda=10000"]),
    "ewc1e5": (4, CITIES, ["--variant", "full", "--set", "strategy.ewc=true", "--set", "train.ewc_lambda=100000"]),
    "mask015": (6, CITIES, ["--variant", "full", "--set", "train.mask_ratio=0.15"]),
    "mask05": (6, CITIES, ["--variant", "full", "--set", "train.mask_ratio=0.5"]),
}
ABLATION_ORDER = (1, 7, 8, 5, 3, 4, 6)
# Post-freeze exception granted by the user on 2026-12-05 (changelog #59): our system with the EWC penalty of the
# Approach (lambda = 1e4, the value fixed in configs/train.yaml before any run), main-comparison seeds.
POST_FREEZE = {"full_ewc": ["--variant", "full", "--set", "strategy.ewc=true"]}

# Clean confirmatory test (docs/design/clean_test_prereg.md, changelog #61): fresh seeds 10-17, each with its own
# injected anomalies, label-free vocabulary cap; cities only; outputs in results/clean_test/. Longest arms first.
CLEAN_OUT = ROOT / "results" / "clean_test"
CLEAN_SEEDS = tuple(range(10, 18))
CLEAN_DATA = ["--set", "data.seed_injection=true", "--set", "data.label_free_cap=true"]
OPT = ["--set", "train.optimizer=adamw_persistent"]
EWC_ON = ["--set", "strategy.ewc=true"]
CLEAN_ARMS = {
    "t_periodic": ["--variant", "off", "--regime", "quarterly"],
    "t_ours_v2": ["--variant", "full"] + EWC_ON + OPT + ["--set", "feedback.rerank=reason_code",
                                                         "--set", "strategy.ewc_anchor_after_canary=true"],
    "t_full_ewc": ["--variant", "full"] + EWC_ON,
    "t_ewc_replay_opt": ["--variant", "off"] + EWC_ON + OPT,
    "t_ewc_replay": ["--variant", "off"] + EWC_ON,
    "t_replay_opt": ["--variant", "off"] + OPT,
    "t_replay": ["--variant", "off"],
    "t_frozen": ["--variant", "off", "--regime", "frozen"],
    "t_chowliu": ["--variant", "off", "--regime", "chowliu"],
}


# Test 2 (docs/design/test2_prereg.md, changelog #63). TU: choose the [UNK] prior's two constants on exploratory
# seed 0 only (rule: highest AUPRC averaged over both cities), with F as reference. T2: the confirmatory runs on
# fresh seeds 20-27; fused arms are computed afterwards by scripts/test2_stats.py from the saved scores.
TUNE_OUT = ROOT / "results" / "test2_tuning"
UNK_GRID = {f"tu_unk_p{p}_k{k}": ["--variant", "full"] + EWC_ON + ["--set", f"train.unk_p={p}", "--set", f"train.unk_k={k}"]
            for p in (0.02, 0.05) for k in (2, 5)} | {"tu_full_ewc": ["--variant", "full"] + EWC_ON}
T2_OUT = ROOT / "results" / "clean_test2"
T2_SEEDS = tuple(range(20, 28))
UNK_CHOSEN = ["--set", "train.unk_p=0.05", "--set", "train.unk_k=5"]  # set from TU before T2 (changelog #63)
T2_ARMS = {
    "t2_periodic": ["--variant", "off", "--regime", "quarterly"],
    "t2_periodic_b": ["--variant", "off", "--regime", "quarterly", "--set", "train.model_seed_offset=1000"],
    "t2_full_ewc_unk": ["--variant", "full"] + EWC_ON + UNK_CHOSEN,
    "t2_full_ewc": ["--variant", "full"] + EWC_ON,
}

# Test 3 (docs/design/test3_prereg.md, changelog #66): the test-2 arms P, F, U on fresh seeds 28-35; the
# Isolation Forest input and the fused arms are computed afterwards by scripts/test3_stats.py.
T3_OUT = ROOT / "results" / "clean_test3"
T3_SEEDS = tuple(range(28, 36))
T3_ARMS = {"t3_periodic": T2_ARMS["t2_periodic"], "t3_full_ewc_unk": T2_ARMS["t2_full_ewc_unk"],
           "t3_full_ewc": T2_ARMS["t2_full_ewc"]}

# Test 4 pilot (docs/design/test4_pilot_prereg.md, changelog #77): design data only. P_U = periodic retraining with
# the frozen [UNK] prior, on the already-opened test-2 seeds 20-27; scripts/test4_pilot_stats.py combines it with
# the saved test-2 scores and applies the pre-registered rule for the number of test-4 seeds.
PILOT_OUT = ROOT / "results" / "test4_pilot"
PILOT_ARMS = {"t4p_periodic_unk": T2_ARMS["t2_periodic"] + UNK_CHOSEN}

# Test 4, small (docs/design/test4_prereg.md, changelog #79): P, P', F, U and P_U on fresh seeds 36-39; IF and the
# fused arms F4 = Fisher(P, F, U, IF), C4 = Fisher(P, P', P_U, IF) are computed by scripts/test4_stats.py.
T4_OUT = ROOT / "results" / "clean_test4"
T4_SEEDS = tuple(range(36, 40))
T4_ARMS = {"t4_periodic": T2_ARMS["t2_periodic"], "t4_periodic_b": T2_ARMS["t2_periodic_b"],
           "t4_full_ewc": T2_ARMS["t2_full_ewc"], "t4_full_ewc_unk": T2_ARMS["t2_full_ewc_unk"],
           "t4_periodic_unk": PILOT_ARMS["t4p_periodic_unk"]}


def build_jobs() -> list[Job]:
    jobs = []
    # main comparison: seed-major so every dataset gets complete seeds early
    for seed in MAIN_SEEDS:
        for ds in ALL:
            jobs.append(Job("A1", ds, "full", seed, CONTINUAL["full"]))
    for name in ("replay", "sft", "ewc", "ewc_replay"):
        for seed in MAIN_SEEDS:
            for ds in ALL:
                jobs.append(Job("A2", ds, name, seed, CONTINUAL[name]))
    for name in BASELINES:
        for seed in MAIN_SEEDS:
            for ds in ALL:
                jobs.append(Job("A3", ds, name, seed, ["--variant", "off", "--regime", name]))
    for number in ABLATION_ORDER:
        for name, (n, datasets, args) in ABLATIONS.items():
            if n != number:
                continue
            for seed in ABL_SEEDS:
                for ds in datasets:
                    jobs.append(Job(f"B{n}", ds, name, seed, args))
    for seed in ABL_SEEDS:
        for ds in ALL:
            stem = OUT / f"{ds}_full_s{seed}"
            jobs.append(Job("B2", ds, "scoring", seed, [], script="run_scoring_ablation.py",
                            requires=[Path(f"{stem}.csv"), Path(f"{stem}_audit.json")]))
    for seed in CLEAN_SEEDS:
        for name, args in CLEAN_ARMS.items():
            for ds in CITIES:
                jobs.append(Job("T", ds, name, seed, args + CLEAN_DATA, out=CLEAN_OUT))
    for name, args in UNK_GRID.items():
        for ds in CITIES:
            jobs.append(Job("TU", ds, name, 0, args + CLEAN_DATA, out=TUNE_OUT))
    for seed in T2_SEEDS:
        for name, args in T2_ARMS.items():
            for ds in CITIES:
                jobs.append(Job("T2", ds, name, seed, args + CLEAN_DATA, out=T2_OUT))
    for seed in T3_SEEDS:
        for name, args in T3_ARMS.items():
            for ds in CITIES:
                jobs.append(Job("T3", ds, name, seed, args + CLEAN_DATA, out=T3_OUT))
    for seed in T2_SEEDS:
        for name, args in PILOT_ARMS.items():
            for ds in CITIES:
                jobs.append(Job("PU", ds, name, seed, args + CLEAN_DATA, out=PILOT_OUT))
    for seed in T4_SEEDS:  # seed-major: each seed completes early
        for name, args in T4_ARMS.items():
            for ds in CITIES:
                jobs.append(Job("T4", ds, name, seed, args + CLEAN_DATA, out=T4_OUT))
    for name, args in POST_FREEZE.items():
        for seed in MAIN_SEEDS:
            for ds in ALL:
                jobs.append(Job("C1", ds, name, seed, args))
    return jobs


def code_manifest() -> dict:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    files = {}
    for top in ("src", "scripts", "configs"):
        for f in sorted((ROOT / top).rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:
                files[f.relative_to(ROOT).as_posix()] = hashlib.sha256(f.read_bytes()).hexdigest()
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": git("rev-parse", "HEAD"),
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"), "git_status": git("status", "--porcelain").splitlines(),
            "sha256": files}


def status(job: Job) -> str:
    if job.output.exists():
        return "done"
    if not all(p.exists() for p in job.requires):
        return "waiting"
    return "todo"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--groups", nargs="*", default=None, help="e.g. A1 A2 A3 B1 B2 ... (default: all)")
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--list", action="store_true", help="print the jobs and their status, run nothing")
    a = ap.parse_args(argv)
    jobs = [j for j in build_jobs() if (a.groups is None or j.group in a.groups)
            and (a.datasets is None or j.dataset in a.datasets)]
    if a.list:
        for j in jobs:
            print(f"{j.group:3s} {status(j):8s} {j.key:40s} {' '.join(j.args)}")
        counts = {s: sum(status(j) == s for j in jobs) for s in ("done", "todo", "waiting")}
        print(f"{len(jobs)} jobs: {counts}")
        return 0
    LOGS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for d in (CLEAN_OUT, TUNE_OUT, T2_OUT, T3_OUT, PILOT_OUT, T4_OUT):
        d.mkdir(parents=True, exist_ok=True)
    qlog = (LOGS / "queue.log").open("a", encoding="utf-8")

    def event(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        qlog.write(line + "\n")
        qlog.flush()

    manifest = OUT / f"code_manifest_{time.strftime('%Y%m%d_%H%M%S')}.json"
    manifest.write_text(json.dumps(code_manifest(), indent=1), encoding="utf-8")
    event(f"code manifest {manifest.name}")
    pending = [j for j in jobs if status(j) != "done"]
    running: dict[str, tuple[subprocess.Popen, Job, float]] = {}
    failed: list[str] = []
    event(f"queue start: {len(pending)} of {len(jobs)} jobs to run, {a.workers} workers x {a.threads} threads")
    while pending or running:
        for key, (proc, job, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[key]
            ok = proc.returncode == 0 and job.output.exists()
            event(f"{'done' if ok else 'FAILED'} {key} rc={proc.returncode} {(time.time() - t0) / 60:.1f} min")
            if not ok:
                failed.append(key)
        while len(running) < a.workers:
            nxt = next((j for j in pending if status(j) == "todo"), None)
            if nxt is None:
                break
            pending.remove(nxt)
            log = (LOGS / f"{nxt.key}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(nxt.command(a.threads), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            running[nxt.key] = (proc, nxt, time.time())
            event(f"start {nxt.group} {nxt.key}")
        if not running and pending:
            if any(not all(p.exists() for p in j.requires) for j in pending):
                event(f"stop: {len(pending)} jobs wait for files no queued job will write")
            break
        time.sleep(5)
    event(f"queue end: {len(failed)} failed {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
