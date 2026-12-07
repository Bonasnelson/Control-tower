# Audit 3b: Week 3 milestone (due Fri Nov 27) and current state

Auditor: requirements auditor (read-only). Performed 2026-12-04, about 00:30. Committed state `9acc891`
(`feature/drift-gate`), plus the uncommitted Week 3 results. Checks run:
- `pytest`: 132 passed, including 19 Week 4 tests in the working tree;
- `checks/gate_values.ts`: 672 checks, 0 mismatches;
- dashboard smoke test: 25 passed;
- report compiled with tectonic: 10 pages;
- the master recomputed the means from the 9 run CSVs;
- a code read.

## 1. Summary
The Week 3 milestone was **met late**: the block started on Dec 3 (#35), and the runs finished on Dec 4 at 00:16.
- All five modules run end to end on Philadelphia, Chicago and Elliptic, with 3 seeds and full epochs.
- The drift gate has a design note, tests and a dashboard page.
- The Approach (about 3.6 pages, 14 numbered equations) is ready for partner review. **Partner review is pending.**
- The VAE question is decided: dropped (#36).

Two results need to be reported, not hidden:
- the M4 re-rank **lowers** Chicago's ranking quality;
- the canary rolls back about 40% of city updates.

On Elliptic the ranking is **below chance**: AUPRC 0.078 against a chance level of 0.128.

## 2. Plan vs reality
| Item | Status | Evidence |
|---|---|---|
| C1 Drift gate M3 | Done | `src/controltower/drift.py` (MMD² permutation test, ADWIN, breadth, decision table). Design note `docs/design/drift_gate.md`, approved (#41) |
| C2 Gate tests; pipeline still runs | Done | `tests/test_drift.py` (15). Full suite 132 passed |
| C3 Five modules, 3 datasets | Done | `results/pipeline/{philadelphia,chicago,elliptic}_full_s{0,1,2}.csv` and `_audit.json`. Logs `results/logs/pipeline_*.log`. Run log `results/logs/pipeline_runs.md` |
| C4 Dashboard | Done | `/api/pipeline/{dataset}` and the *Drift gate* page. Value check 672/0. Smoke test 25 passed |
| R1 Approach, 3.5 pages | Done (pending partner review) | `report/main.tex` §3, pages 2–6 of the compiled PDF. Eq.↔code table in `docs/review/approach-week3.md` |
| R2 No datasets in the Approach | Done | §3 names no dataset |
| R3 Only what is built | Done | The VAE is named only as "not built". The `filtered` rule is described |
| M1–M4 (master) | Done | Gate approved (#41). Equations matched to code. Review file marks the partner review PENDING. VAE dropped (#36) |
| A Audit | This file | – |

Rules:
- Every commit uses one git identity (the user).
- The Week 3 code sits on `feature/drift-gate` in two commits, `49eeb1e` and `9acc891`. Neither uses the `code:`/`report:` prefixes, and each mixes code, report and results, so the "one commit per task" rule was not followed.
- `939b90a` (on `master`) committed `.claude/skills/**`, which is tool config, not project code.
- None of this changes a result.

## 3. Results check (master recomputed from the CSVs; mean ± std over seeds 0–2, experiences with known fraud)
| Dataset | AUPRC before → after M4 re-rank | Recall@1% before → after | Rollbacks / 30 updates | Records kept out by the gate (injected among them) |
|---|---|---|---|---|
| Philadelphia | 0.597 ± 0.011 → 0.605 ± 0.019 | 0.77 ± 0.03 → 0.79 ± 0.01 | 12 | 686 (60) |
| Chicago | 0.936 ± 0.019 → 0.824 ± 0.039 | 0.98 ± 0.01 → 0.88 ± 0.05 | 13 | 1,109 (79) |
| Elliptic | 0.078 ± 0.001 → 0.078 ± 0.001 | 0.001 → 0.001 | 0 | 10,443 (31) |

What the table shows:
- **M4 hurts Chicago.** The re-rank lowers the scores of records near confirmed normals, and on Chicago some injected anomalies sit near them. This is a real negative result. Ablation 5 (`no_feedback`) measures it on 3 seeds. Do not tune γ or ε after seeing it: the freeze applies.
- **The canary rolls back often.** On the cities, 40–43% of updates are rolled back. With 80 known-bad canary records, δ = 0.05 means 4 records. Rollback is therefore sensitive to canary noise, and the Experiments section must say so. Ablation 8 (`no_rollback`) measures the cost.
- **Elliptic is below chance.** AUPRC is computed on the labelled rows. There, the illicit share per experience (the chance-level AUPRC) is 0.046–0.228, mean 0.128 (master's check, seed 0). AUPRC 0.078 is therefore below chance: the model finds illicit transactions *less* surprising than licit ones. Recall@1% is about 0. Canary recall is about 0, so a rollback can never trigger. The gate keeps 2.7k–4.1k records per seed out of training, but only 7–15 of them are known illicit. R4 holds (the dataset is run), but the report must state that the unsupervised masked model does not detect Elliptic's illicit class, and must give the chance level next to the AUPRC. XGBoost with delayed labels (Week 4 baseline) shows what a supervised model reaches on the same stream.
- **The gate does something on all three datasets.** Regime changes are confirmed 6, 12 and 11 times. On the cities the gate kept out 139 of the injected anomalies.

## 4. Changes since the last audit (#34–#49)
- #34–#41 are Week 3 decisions, each with a reason and a decider. The two user decisions (#36 VAE dropped, #37 own M4/M5) are logged as user decisions.
- #35 records the late start honestly.
- #42 says Week 4 starts only when Week 3 is finished. #46 then started Week 4's non-compute work during the Week 3 runs, at the user's request. That is consistent, because no Week 4 run started before the Week 3 runs ended (queue start 00:18, last Week 3 run 00:16).
- #43–#45 settle open points from audit 3 (IBM dropped, ablation 7 defined, fused score implemented).
- New since the runs: the metric alert budget (`evaluation.alert_budget`) is now separate from the analyst budget. Otherwise ablation 5 would change the Recall@1% metric itself. The Week 3 numbers are unchanged (both are 0.01). Logged as #50.

## 5. Requirements table
| Req | Status | Evidence | What to fix |
|---|---|---|---|
| R1 Novelty | PARTIAL | M3–M5 now run, so the claim's distinguishing parts exist. The hypothesis metric (alert volume at equal recall) is in the Week 4 runner. No hypothesis result exists yet | Week 4: periodic-retraining baselines and the hypothesis table (`scripts/make_tables.py`). The Introduction must claim only what the results show |
| R2 Approach | PASS (pending partner) | 14 numbered equations. Each is mapped to code in `docs/review/approach-week3.md`. Figures 1 and 2 match the code | Partner review |
| R3 Ablations | PARTIAL | Week 2 strategy and filtered-replay ablations are in the report. Ablations 1–8 are queued (`scripts/run_queue.py`, 3 seeds) | Week 4 runs, then the ablation discussion |
| R4 Datasets | PASS | 3 datasets, 3 seeds each, full epochs | Report the below-chance Elliptic result, with the chance level |
| R5 Placement | PASS | Datasets only in §4.1. The Approach is dataset-free | – |

## 6. Risks
- Week 4 compute is about 34 h on 12 logical cores, and the freeze is about Dec 5 evening. If the queue falls behind, the low-priority ablations (6, then 4) are the ones to cut. Do not cut seeds of the main comparison.
- The Week 4 runs record commit `9acc891+dirty`. The queue's `results/final/code_manifest_*.json` holds a SHA-256 of every source file, so the runs can be matched to the commit the user makes. That commit should be made before the freeze.
- The report has 10 pages now. The Introduction, Experiments, Conclusion and Abstract are still `\todo` (Week 4–5).

## 7. Required actions (through the master)
- User:
  - commit the Week 3 results (seeds 1–2, logs) and the Week 4 code;
  - give the partner review of the Approach.
- Code agent: finish the Week 4 queue.
- Report agent: Introduction and Experiments (setup now; results after the freeze), stating the Chicago M4 result, the rollback rate and the below-chance Elliptic result.
- Master: check numbers against `results/tables/numbers.json`.
