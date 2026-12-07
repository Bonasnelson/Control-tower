# Pre-registration: test 3, third detector and [UNK] input in the fusion (changelog #66)

Written 2026-12-06, after test 2 (#65) and the exploratory check of the research candidates on seeds 20–27 (`docs/research/25_test2_followup.md`), and **before any run on seeds 28–35**. Freeze exception requested by the user ("test the good ones and see if they give better results").

Every choice below is fixed. A change after the first T3 run is allowed only to fix a bug; any such fix triggers a re-run of all T3 arms and is disclosed. Nothing is tuned: every constant comes from test 2 or from the research reports.

## 1. Background (exploratory only: seeds 20–27 were opened by test 2)
- Test 2 confirmed Fisher(P, F) > P, > F and > Fisher(P, Pb) on both cities (8/8 seeds each).
- On the same seeds, adding Isolation Forest (IF) as a third Fisher input gave +0.039 (Phil.) and +0.098 (Chic.) AUPRC over Fisher(P, F), 8/8 seeds each, mostly through global anomalies, at a cost in local AP.
- Adding U (F + [UNK] prior) as a fourth input gave a further +0.035 / +0.009 and recovered most of the local AP.

## 2. Arms (cities only; data flags of the clean test: `data.seed_injection=true`, `data.label_free_cap=true`)
**Run arms** (queue group T3, outputs in `results/clean_test3/`), identical to test 2:

| Code | Name | Definition |
|---|---|---|
| P | `t3_periodic` | Fresh model on all past data after E1, E4, E7, E10 |
| F | `t3_full_ewc` | Week 4 system + EWC (gate, ε-ball feedback, canary), old optimizer |
| U | `t3_full_ewc_unk` | F + [UNK] prior, `unk_p` = 0.05, `unk_k` = 5 (as in test 2) |

**Computed arm:** IF = `stream_baselines.iforest_scores` (frequency features, 200 trees, at most `MAX_FIT` records), fitted on E1..E_{e-1} with `seed` = run seed, scoring E_e. Label-free, no training run.

**Fused arms** (`scripts/test3_stats.py`, rank p-values within each experience, `src/controltower/fusion.py`):

| Code | Rule |
|---|---|
| FPF | Fisher(P, F): the detector confirmed in test 2 |
| F3 | Fisher(P, F, IF) |
| F4 | Fisher(P, F, U, IF) |
| LW4 | Learned weights over (P, F, U, IF), `fusion.LearnedWeights` (budget 1 %, `min_class` 3, C = 1). Secondary; uses the analyst's verdicts on past alerts |

Seeds **28–35** (8 seeds), never run before: 3 run arms × 2 cities × 8 = **48 runs**.

## 3. Hypotheses (per city; unit = seed; primary metric = AUPRC averaged over E5–E10, from the saved scores)
- **H8:** F3 > FPF. A label-free third detector improves the confirmed fusion.
- **H9:** F4 > F3. Adding the [UNK] continual model improves it further.

Test as in tests 1 and 2: one-sided exact paired sign-flip (256 patterns), family of 4 tests (2 hypotheses × 2 cities), Holm, α = 0.05; reported with mean difference, 95 % seed-bootstrap CI, d_z and seeds in favour. Not supported if the Holm-adjusted p ≥ 0.05. A result on one city is not generalised to the other.

## 4. Secondary (descriptive, no correction)
- AV@80 %, AP global and AP local for every arm. **The report must state** that IF's gain acts through the global anomalies, whose injection (never-seen values, amounts 2–5× the 99.9 % quantile) is what a frequency-feature forest isolates, and must report the local-AP cost.
- LW4 vs F4.
- Alert threshold: top 1 % vs SPOT (`fusion.spot_threshold`, q = 5e-3, u_q = 0.95, fitted on the batch) on FPF, F3 and F4: mean alerts, recall and precision per experience.
- Training minutes: F3 costs P + F; F4 costs P + F + U (IF fits in seconds).
- U vs F (replication of H7, descriptive only).

## 5. Procedure
1. Implement `LearnedWeights`, `spot_threshold` (with unit tests), the T3 queue group and `scripts/test3_stats.py`; check `test3_stats.py` on seeds 20–27 (it must reproduce report 25: FPF 0.833 / 0.770, F3 0.872 / 0.868, F4 0.907 / 0.877).
2. Run T3 (48 jobs). The results are not opened until all jobs have finished.
3. Run `scripts/test3_stats.py`. Report all of it, including any unsupported hypothesis.
