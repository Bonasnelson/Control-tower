# Week 4 run plan (final runs, baselines, ablations)

Master + code agent, 2026-12-04. Approved by the master within the scope the user chose (changelog #47, #48).
Every run goes through `scripts/run_pipeline.py`. All runs share the same seeds, the same experiences, the same canary
hold-out and the same metrics, so the comparison is fair. Experiment freeze: about Dec 5 evening (#47). After the
freeze, a new run needs a written exception from the user.

## Protocol (all runs)
- Predict-then-learn over 10 experiences. Cities use the `linear_spread` scenario (injected anomalies in E5–E10);
  Elliptic uses 5 time steps per experience (shutdown at step 43, inside E9).
- Evaluation on E2–E10, on the experiences that contain known fraud. Metrics:
  - AUPRC and Recall@1% (alert budget);
  - **alert volume at equal recall**: the share of an experience's records that must be alerted to catch 80% of its
    known fraud (the hypothesis metric);
  - false alerts in the top 1%;
  - canary recall and rollbacks;
  - training time;
  - buffer memory (MB).
- Every run is logged in `results/logs/pipeline_runs.md` (command, git commit, start and end time).
  `configs/pipeline.yaml` and `configs/train.yaml` hold every hyper-parameter; overrides are on the command line
  (`--set section.key=value`); `--name` names the run and its output files; `--regime` picks a baseline.

## A. Main comparison: 5 seeds (0–4) × 3 datasets
| Name | What it is | How it runs |
|---|---|---|
| `full` | Our system: gate + feedback + canary + random replay | `--variant full --name full` (seeds 0–4 re-run, #49) |
| `replay` | v1: fine-tuning + random replay, modules off | `--variant off --name replay` |
| `sft` | Fine-tuning, no replay | `--variant off --set strategy.replay_rule=none --name sft` |
| `ewc` | EWC, no replay | `--variant off --set strategy.replay_rule=none --set strategy.ewc=true --name ewc` |
| `ewc_replay` | EWC + random replay | `--variant off --set strategy.ewc=true --name ewc_replay` |
| `sel` | Fresh model on the last experience | `--variant off --regime sel --name sel` |
| `jel` | Fresh model on all experiences so far | `--variant off --regime jel --name jel` |
| `quarterly` | Fresh model every 3 experiences on all data so far, frozen in between | `--variant off --regime quarterly --name quarterly` |
| `window` | Fresh model on the last 3 experiences | `--variant off --regime window --name window` |
| `iforest` | Isolation Forest refit on all records so far | `--variant off --regime iforest --name iforest` |
| `xgboost` | XGBoost on the labelled records of earlier experiences (delayed labels) | `--variant off --regime xgboost --name xgboost` |

Fresh-model baselines have no replay, gate, feedback or rollback. The canary is measured but never rolls back, so it
is comparable.

## B. Ablations: seeds 0–2; both cities (Elliptic only for ablation 1)
| # | Ablation | Settings (the `full` run is the reference) |
|---|---|---|
| 1 | Drift gate | `no_gate` (always update) vs `full` (gated update); cities and Elliptic |
| 2 | Scoring function | recon error, field surprisal, latent distance, Isolation Forest, **fused** (mean percentile rank of the first three on the training records seen so far). Re-scores the saved `full` model versions (`scripts/run_scoring_ablation.py`); no training; cities and Elliptic |
| 3 | Replay buffer | rules diversity, high_error, filtered (size 2,000); sizes 1,000 and 4,000 (random) |
| 4 | EWC strength | `full` + EWC with λ ∈ {10³, 10⁴, 10⁵} (λ = 0 is `full`) |
| 5 | Analyst feedback | `no_feedback`; alert budget (labels used) 0.5% and 2% vs 1% |
| 6 | Mask ratio | ρ ∈ {0.15, 0.5} vs 0.3 |
| 7 | Percentile calibration | `fixed_threshold` (canary threshold fixed at E1) vs calibrated (#44) |
| 8 | Canary rollback | `no_rollback` vs rollback |

## Run order (priority)
1. A `full` seeds 0–4. 2. A continual (`replay`, `sft`, `ewc`, `ewc_replay`). 3. A baselines (`quarterly`, `window`,
`sel`, `iforest`, `xgboost`, then `jel`, the most expensive). 4. B ablations 1, 7, 8, 5, 3, 4, 6. 5. B ablation 2
(inference only).
Runs are queued with `scripts/run_queue.py` (4 parallel processes, 3 threads each); each finished run appends to the
run log, so a stopped queue resumes without repeating finished runs.

## Time estimate
Measured under load (Week 3): a city run takes 17–25 min and an Elliptic run about 50 min, with 5 processes in
parallel. A: about 165 runs (fresh-model baselines cost 1–4.5 run units). B: about 99 runs + inference. Total about
34 h of wall-clock time on this machine.

## Outputs
Every Week 4 run uses `--out-dir results/final`: `results/final/<dataset>_<name>_s<seed>.csv` + `_audit.json`
(committed: small), `results/final/scores/` (per-experience scores, gitignored), `results/final/versions/` (gitignored).
The Week 3 runs stay in `results/pipeline/` (milestone evidence, seeds 0–2). `scripts/make_tables.py` turns them
into `report/tables/*.tex`, `report/figures/*.pdf` and `results/tables/*.md`.

## Status (2026-12-04, 00:30)
- Queue started at 00:18 (`results/logs/final/queue.log`, code manifest `results/final/code_manifest_20261204_001833.json`).
  Progress: `python scripts/run_queue.py --list`. The queue resumes after a stop, skipping finished jobs.
- Metrics use `evaluation.alert_budget` (0.01). Ablation 5 changes only the analyst budget `feedback.budget` (#50).
- Ablation 2: `scripts/run_scoring_ablation.py` re-scores the saved `full` versions. It refuses to write if the
  re-scored field surprisal does not reproduce the run's `raw_auprc`.
- Tables and figures: `python scripts/make_tables.py` (tested in `tests/test_make_tables.py`). The main table has a
  chance-level row (`results/tables/chance.json`, `--chance` recomputes it) (#53).
- Consistency check for audit 4: `full` seeds 0–2 in `results/final/` use the same code path as the Week 3 runs in
  `results/pipeline/`, so their AUPRC must match.

## Status (2026-12-05, 03:30): queue finished, freeze in effect
- 273 of 273 jobs done, 0 failed; queue end Dec 5 03:23. Freeze from then on (#56).
- `python scripts/make_tables.py` writes `report/tables/*.tex`, `report/figures/*.pdf` and `results/tables/*`,
  including `per_experience.md` (the values behind the AUPRC figure) (#58).
- Main result: the hypothesis is not supported (#57). Discussed in report §1, §4.4 and §4.5.
