# Audit 4: Week 4 (final runs, baselines, ablations; due Dec 4–5)

Auditor: requirements auditor (read-only). Performed 2026-12-05, about 03:45, on `feature/final-runs` at `9417916` plus
the uncommitted Week 4 results and report text. Checks run:
- the queue log;
- `pytest`: 133 passed;
- the report compiled with tectonic;
- the code manifest compared with the files on disk;
- the master's independent recomputation of key cells from the result CSVs;
- a read of the new report text against `results/tables/`.

## 1. Summary
Week 4's compute work is **complete**.
- The queue finished on Dec 5 at 03:23: 273 of 273 jobs, 0 failed.
- Coverage: the main comparison with 5 seeds × 3 datasets × 11 methods; ablations 1–8 with 3 seeds; one script for all tables and figures.
- The freeze is in effect from 03:23, before the planned Dec 5 evening.
- The Introduction and the Experiments section (setup, results, ablations) are drafted from script numbers only.
- **Partner review is pending** for both.

**The main result is negative, and the report says so:**
- Periodic retraining reaches 80% recall with fewer alerts than our system on both cities, in 5 of 5 seeds.
- The hypothesis is not supported (#57).
- The modules improve the continual model they are built on (v1). The canary rollback is the most useful module.
- On Elliptic no unsupervised method is above chance.

## 2. Plan vs reality (Week 4 brief)
| Item | Status | Evidence |
|---|---|---|
| 5-seed final runs, CL methods + drift gate | Done | `results/final/{ds}_{full,replay,sft,ewc,ewc_replay}_s{0..4}.csv`, 75 runs |
| All baselines, same seeds, splits and metrics | Done | quarterly, window, SEL, JEL, Isolation Forest, XGBoost: 90 runs, same `run_pipeline.py` evaluation path |
| Ablations 1–8 | Done | 1, 3–8: 99 runs (seeds 0–2). 2: 9 re-scoring jobs. `scoring_*.csv` reproduces the runs' field-surprisal AUPRC (the script refuses to write above 1e-4) |
| One script for all tables/figures, mean ± std | Done | `scripts/make_tables.py` → 7 `.tex`, 2 figures, `results/tables/*.md`, `numbers.json`. 7 tests |
| Introduction (~1.25 p.) | Done (pending partner) | About 1.1 pages, including the headline paragraph |
| Experiments (~4.25 p.) | Done, **too long** (pending partner) | About 7.4 pages: 4.1 datasets, 4.2 baselines, 4.3 setup, 4.4 results, 4.5 ablations, 11 tables, 1 figure |
| Master: numbers check | Done | Key cells recomputed from the CSVs, all equal. 3 caption/format bugs fixed, no number changed (#58). Claim table in `docs/review/intro-experiments-week4.md` |
| Master: enforce freeze | Done | #56. All runs come from one code state |
| Drafts marked partner-review pending | Done | `docs/review/intro-experiments-week4.md` |
| Auditor | This file | – |

## 3. Results check
Mean ± std over seeds 0–4 on the experiences with known fraud (`results/tables/main.md`, `hypothesis.md`):

| | Ours | v1 (FT + replay) | Periodic | JEL | EWC + replay | XGBoost | Chance |
|---|---|---|---|---|---|---|---|
| Philadelphia AUPRC | 0.62 | 0.56 | 0.76 | 0.78 | 0.68 | 0.58 | 0.003 |
| Philadelphia AV@80% | 1.1 | 1.4 | 0.4 | 0.4 | 0.6 | 24.6 | 80 |
| Chicago AUPRC | 0.79 | 0.74 | 0.94 | 0.94 | 0.90 | 0.67 | 0.003 |
| Chicago AV@80% | 0.9 | 0.9 | 0.3 | 0.3 | 0.3 | 19.1 | 80 |
| Elliptic AUPRC | 0.08 | 0.08 | 0.08 | 0.08 | 0.08 | 0.80 | 0.128 |

- **Hypothesis:** ours is lower in 0/5 seeds against periodic retraining and against the sliding window on both
  cities. On Elliptic all neural methods sit near the random 80%. The report states this in §1 and §4.4.
- **Training cost:** ours takes about half the training time of periodic retraining (16 vs 30 min on Philadelphia, 13 vs 24 on Chicago).
- **Ablations (seeds 0–2):**
  - Without rollback, Chicago's AUPRC falls from 0.82 to 0.71.
  - The gate helps Chicago (0.82 vs 0.79).
  - Feedback hurts Chicago (0.87 without it).
  - EWC λ = 10⁴ raises AUPRC to 0.73 and 0.88.
  - Field surprisal is the best scorer.
  - On Philadelphia the gate arms are identical. The master traced this: the gate excluded records only in E9 and E10, E9 was rolled back in both arms, and E10's update scores nothing. This is a property of the runs, not a bug, and the report explains it.
- **Rollbacks:** 4.2 (Philadelphia) and 3.4 (Chicago) of 9 updates per run. Elliptic has 0, because canary recall is about 0.

## 4. Reproducibility and freeze
- Code: the manifest `results/final/code_manifest_20261204_001833.json` (48 files) matches the files on disk. The only difference is `scripts/make_tables.py`, which no run executes. #55 matched the same manifest to commit `29aa775`. All 273 runs therefore come from committed code.
- The run log records `9417916+dirty` for runs that started after the user's later commits. That is the HEAD at start time. The code those runs executed is unchanged, as the manifest shows.
- Week 3 vs Week 4 `full` seeds 0–2 (#55):
  - identical on the cities;
  - on Elliptic, AUPRC differs by ≤ 0.0035 because of the thread count.
- Freeze: no run after 03:23. Questions that would need a new run (e.g. our system with EWC, raised by ablation 4) are listed as open and are **not** run without the user's exception.

## 5. Changes since the last audit (#50–#58)
#50–#55 were seen in audit 3b or are reproducibility evidence. New:
- **#56: queue end and freeze.**
- **#57: hypothesis not supported.**
  - Logged as weakening R1.
  - No parameter was changed after the results. The ablation grid was fixed in `docs/design/week4_runs.md` before the queue started.
- **#58: table-script fixes.**
  - Format only. The auditor compared the `.md` tables of the first build with the final build, row by row for the main table and spot checks for the others. They are the same, apart from the corrected seeds note and the new `per_experience.md`.

Rules:
- All five commits since `9acc891` use the user's identity and the `code:`/`report:` prefixes.
- None has a Co-Authored-By line.
- The earlier finding (commits mixing code, report and results) has not recurred.

## 6. Requirements table
| Req | Status | Evidence | What to fix |
|---|---|---|---|
| R1 Novelty | PARTIAL | The system (gate + feedback + canary on a masked-feature CL model) is built and compared with 10 methods. The hypothesis it was built for is **not supported**. §1 and §4.4 say so | The Conclusion and Abstract (Week 5) must state the contribution as the system and its evaluation, including the negative result. No claim of fewer alerts than scheduled retraining |
| R2 Approach | PASS (pending partner) | Unchanged since audit 3b | Partner review. Week 5 Approach-vs-code check |
| R3 Ablations | PASS | Ablations 1–8 run and discussed (§4.5, `tab:ablations`, `tab:scoring`). Week 2 ablations kept | Page budget (see risks) |
| R4 Datasets | PASS | 3 datasets, 5 seeds (main), 3 (ablations). Elliptic below chance is reported with the chance level and the supervised reference | – |
| R5 Placement | PASS | Datasets only in §4.1. Results only in §4 and the §1 summary | – |

## 7. Risks
- **Page budget (high).** The report has 16 pages (limit 12–14), and Experiments takes about 7.4 pages against 4.25 planned. The Abstract and Conclusion are still to be added. Week 5 layout must remove or merge tables. Candidates are in the review file. Font 10 must stay.
- The negative result changes the paper's story. The Conclusion and Abstract must follow the tables, not the proposal.
- The Week 5 fresh-clone test must regenerate the tables from `results/final/` (committed CSVs). Re-running all 273 jobs is about 27 h and out of scope.

## 8. Required actions (through the master)
- User:
  - commit the Week 4 results, the table script fixes and the report text (per-task file sets in the master's note);
  - partner review of the Approach, the Introduction and the Experiments;
  - decide on question 6 (an exception for an "ours + EWC" run, or not).
- Report agent (Week 5): layout to ≤ 14 pages; Conclusion and Abstract from the final tables.
- Code agent (Week 5): README, then a fresh-clone test that runs `make_tables.py` and `pytest`.

## 9. Addendum (2026-12-05, 09:45): post-freeze variant "Ours + EWC" (#59, #60)
- **Exception:** granted by the user after the results; logged before the runs started (#59).
  - Queue group C1, 15 runs, 0 failed.
  - Its own code manifest: `results/final/code_manifest_20261205_074002.json`.
  - The run code is unchanged. Only `run_queue.py` gains the C1 jobs, and `make_tables.py` gains a table row.
- **Check:** seeds 0–2 on the cities reproduce ablation 4 at λ = 10⁴ exactly (max AUPRC difference 0.0).
- **Result:**
  - Alert volume 0.6% (Philadelphia) and 0.3% (Chicago).
  - Equal to periodic retraining on Chicago; still above it on Philadelphia.
  - AUPRC still below periodic retraining and JEL.
  - On top of EWC + replay, the modules add +0.04 AUPRC on Philadelphia and nothing on Chicago.
- **Reporting:** the report labels the variant *post hoc*, says it was motivated by ablation 4 on the same streams, and keeps the original rows. The hypothesis wording is "not supported for the system as specified". The auditor accepts this.
- **R1:** stays PARTIAL. The Conclusion and Abstract must not present the post hoc tie on Chicago as confirmation of the hypothesis.
- The freeze is back in effect. Any further run needs another exception from the user.
