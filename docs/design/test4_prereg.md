# Pre-registration: test 4 (small), alert volume of the final detector (changelog #79)

**Written:** 2026-12-07, after the test-4 pilot (#78) and **before any run on seeds 36–39**. It is committed, pushed and tagged `test4-prereg` before the first job of queue group `T4`.
**Freeze exception:** user, 2026-12-07 ("i only need you to do a small test and update the statistical results"), with the design chosen by the user: 4 fresh seeds, cities pooled.

Every choice below is fixed. A change after the first T4 run is allowed only to fix a bug; any such fix is disclosed, and if it touches a run, all T4 arms are re-run.

## 1. Deviation from the pilot rule (disclosed)
The pilot (#77, #78) gave d* = 0.60, and its pre-registered rule asked for **24** fresh seeds per city, with each city tested separately. At the user's request this test uses **4** seeds. With 4 seeds per city, the exact sign-flip test cannot reach p < 0.05 (smallest p = 1/16), so the two cities are **pooled**: the unit is one (city, seed) pair, giving 8 units and a smallest p of 1/256. Consequences, to be stated wherever these results are reported:
- a supported hypothesis is a claim about the two cities together, not about each city;
- per-city numbers are descriptive only;
- on Philadelphia the pilot's F4–C4 gap was about 3 %, so H11 is driven mostly by Chicago if it passes;
- the pilot's power target (24 seeds) is not met.

H12 (audit-style anomaly families) from the test-4 draft is **dropped**: it needs a new anomaly generator, which is out of scope for a small test. Elliptic is not run.

## 2. Arms (cities only; clean-test data flags `data.seed_injection=true`, `data.label_free_cap=true`)
**Run arms** (queue group T4, outputs in `results/clean_test4/`), each identical to its test-2 or pilot arm:

| Code | Name | Definition |
|---|---|---|
| P | `t4_periodic` | Fresh model on all past data after E1, E4, E7, E10 |
| P' | `t4_periodic_b` | P with `train.model_seed_offset=1000` |
| F | `t4_full_ewc` | Week 4 system + EWC |
| U | `t4_full_ewc_unk` | F + [UNK] prior, `unk_p` = 0.05, `unk_k` = 5 |
| P_U | `t4_periodic_unk` | P + the same [UNK] prior (the pilot arm) |

**Computed arm:** IF = `stream_baselines.iforest_scores`, fitted on E1..E_{e-1} with `seed` = run seed, scoring E_e, as in test 3.

**Fused arms** (`scripts/test4_stats.py`, Fisher's rule on rank p-values within each experience):
- F4 = Fisher(P, F, U, IF): the final detector (test 3);
- C4 = Fisher(P, P', P_U, IF): the matched control, with the same number of inputs and no continual model;
- C3 = Fisher(P, P', IF): descriptive only.

Seeds **36–39**, never run before: 5 arms × 2 cities × 4 seeds = **40 runs**, 6 workers × 2 threads, CPU only.

## 3. Hypotheses
Metric: AV@80, the percentage of records that must be alerted to catch 80 % of the known fraud, averaged over the experiences with known fraud (`test2_stats.run_metrics`). For each unit i (city, seed):
- **H10:** the final detector needs at least 20 % fewer alerts than periodic retraining. d_i = log 0.8 − log(AV_F4,i / AV_P,i); supported if mean(d) > 0.
- **H11:** the final detector needs fewer alerts than the matched control. d_i = −log(AV_F4,i / AV_C4,i); supported if mean(d) > 0.

Test: one-sided exact paired sign-flip over the 8 units (256 patterns), Holm over the 2 tests, α = 0.05. Not supported if the Holm-adjusted p ≥ 0.05. Reported with the geometric-mean ratio, its 95 % unit-bootstrap CI, d_z and the units in favour.

## 4. Secondary (descriptive, no correction)
- Per city: the geometric-mean ratios and the seeds in favour for H10 and H11.
- AUPRC, AV@80, AP global and AP local of every arm, per city.

## 5. Procedure
1. Implement the T4 queue group and `scripts/test4_stats.py`. Code check on the opened seeds 20–27 (test-2 scores plus the pilot's P_U): it must reproduce the pilot's F4/C4 ratios, 0.969 (Philadelphia) and 0.700 (Chicago). Done: `docs/research/explore25/test4_check.md`.
2. Commit, push and tag `test4-prereg`. Then run T4 (40 jobs). A crashed job is re-run on the same seed, at most twice. The results are not opened until all jobs have finished.
3. Run `scripts/test4_stats.py` and report all of it, including any unsupported hypothesis, in the report (with the deviation in §1).
