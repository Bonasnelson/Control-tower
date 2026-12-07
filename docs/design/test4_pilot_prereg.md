# Test 4 pilot: pre-registration (design data only)

**Written:** 2026-12-07, before any pilot run. It is committed, pushed and tagged `test4-pilot-prereg` before the first job of queue group `PU`.
**Changelog:** #77. **Freeze exception:** user, 2026-12-07 ("go ahead with the 2 first recommended", after the second expert panel voted 5/5 for a pilot first).

## Purpose
Test 4 (to be pre-registered separately, before its own runs) asks two things:
- **H10:** whether the final detector F4 = Fisher(P, F, U, IF) needs at least 20% fewer alerts than periodic retraining P at 80% recall;
- **H11:** whether F4 needs fewer alerts than a matched control with the same number of inputs and no continual model, C4 = Fisher(P, P', P_U, IF).

P_U (periodic retraining with the `[UNK]` prior) has never been run, so the power of H11 cannot be judged: it is 0.93–1.00 if P_U is weak and about 0 if P_U is as useful as U (draft power analysis).

This pilot measures the F4–C4 effect on seeds that are **already opened**, and uses it **only** to fix the number of fresh test-4 seeds. Pilot numbers are design data: they are never evidence for any hypothesis and are never pooled with test-4 seeds.

## Runs
- **Arm:** P_U = periodic retraining exactly as `t2_periodic` (retrain after E1, E4, E7, E10 on all data so far), plus the `[UNK]` prior with the frozen constants of test 2: `train.unk_p=0.05`, `train.unk_k=5`. Same data options as tests 2 and 3 (`data.seed_injection=true`, `data.label_free_cap=true`).
- **Seeds and cities:** 20–27 (the test-2 seeds), Philadelphia and Chicago: 16 runs (queue group `PU`, outputs in `results/test4_pilot/`).
- **Machine:** 6 workers × 2 threads, CPU only (training times are not compared).
- **The other inputs** (P, P' = P with model seed + 1000, F, U) are the saved test-2 scores, unchanged. IF is fitted at analysis time exactly as in test 3.

## Analysis (script `scripts/test4_pilot_stats.py`, written and code-checked before the runs)
For each city and seed:
- d_i = log(AV80_F4,i / AV80_C4,i), where AV80 is the test-3 metric (mean over the experiences with known fraud of the share of records alerted to catch 80% of it);
- d_z = −mean(d) / sd(d), shrunk by Hedges' factor J = 0.889 (n = 8);
- d* = the smaller shrunk d_z of the two cities.

## Decision rule (applied mechanically)
| d* | Test-4 seeds | H11 |
|---|---|---|
| ≥ 0.85 | 16 (36–51) | confirmatory |
| 0.30 – 0.85 | 24 (36–59) | confirmatory |
| < 0.30 | 16 (36–51) | stays in the pre-registration, but declared underpowered / likely null **before** any test-4 result is seen |

## What the pilot may not change
- It may not drop or rephrase H11, change the control C4, re-tune P_U or its `[UNK]` constants, change α or the Holm families, or switch the metric.
- The only permitted change is a crash or bug fix that leaves the frozen settings unchanged, logged as a deviation.
- A job that crashes is re-run on the same seed, at most twice. If it still fails, the pilot is reported as incomplete, and test 4 uses 16 seeds with H11 declared underpowered.

## Reporting
`results/test4_pilot/pilot.md` and `pilot.json` (design data only), and a changelog row with the verdict. The report may mention the pilot only as design data.
