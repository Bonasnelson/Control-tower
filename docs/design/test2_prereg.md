# Pre-registration: test 2, score fusion and [UNK] prior (changelog #63)

Written 2026-12-06, after the clean test (#62) and the second research round (`docs/research/16`–`18`), and **before any run on seeds 20–27**. Approved by the user as a freeze exception ("Full test 2").

Every choice below is fixed. A change after the first T2 run is allowed only to fix a bug, and any such fix triggers a re-run of all T2 arms and is disclosed. The two [UNK] constants are the one exception, and only *before* T2 starts: they are set by the tuning rule in §5 and written into §2 and `scripts/run_queue.py` (`UNK_CHOSEN`) before the first T2 job.

## 1. Background (exploratory evidence only: seeds 10–17 were already seen)
- **Fisher fusion.** Fisher fusion of the rank p-values of periodic retraining (P) and the Week 4 system + EWC (F) got AUPRC 0.830 on Philadelphia and 0.808 on Chicago, against 0.740 and 0.728 for the best single arm, and it was best in 8/8 seeds in each city. The fusion rule was chosen after seeing these seeds.
- **Why the O1 optimizer failed.** Embedding rows of values never seen in training keep their random initial norm (about 4) instead of decaying to 0. Normal records with a new value then outscore local anomalies. A learned [UNK] input addresses this directly; it has not been tested.
- **Count scores.** Min-p fusion with two count scores (amount tail, pairwise observed/expected) got 0.888 on Chicago. These scores match how the anomalies are injected, so they are **secondary only**.

## 2. Arms (cities only; data flags of the clean test: `data.seed_injection=true`, `data.label_free_cap=true`)
**Run arms** (queue group T2, outputs in `results/clean_test2/`):

| Code | Name | Definition |
|---|---|---|
| P | `t2_periodic` | Fresh model on all past data after E1, E4, E7, E10 |
| Pb | `t2_periodic_b` | P with model seed = run seed + 1000. Same data, anomalies and canary. **Control** for "two models of any kind" |
| F | `t2_full_ewc` | Week 4 system + EWC (gate, ε-ball feedback, canary), old optimizer |
| U | `t2_full_ewc_unk` | F + [UNK] prior, `unk_p` = 0.05, `unk_k` = 5 (set by §5 on seed 0 before T2) |

**Fused arms**, computed by `scripts/test2_stats.py` from the saved scores within each experience (`src/controltower/fusion.py`; rank p-value p = #{s_j ≥ s_i}/(n+1)):

| Code | Rule |
|---|---|
| FPF | Fisher(P, F) = −2(log p_P + log p_F) (**the proposed detector**) |
| FPPb | Fisher(P, Pb) (control) |
| FPU | Fisher(P, U) (secondary) |
| MPF, MP, MC | min-p(FPF, tail, OE), min-p(P, tail, OE), min-p(tail, OE). Secondary, with the injection caveat |

Seeds **20–27** (8 seeds), never run before: 4 run arms × 2 cities × 8 = **64 runs**.

## 3. Hypotheses (per city; unit = seed; primary metric = AUPRC averaged over the experiences with fraud, E5–E10, computed from the saved scores for every arm)
- **H4:** FPF > P
- **H5:** FPF > F
- **H6:** FPF > FPPb. The fusion gain is more than combining two models of the same kind.
- **H7:** U > F. The [UNK] prior improves the continual system.

Test, as in the clean test:
- one-sided exact paired sign-flip test (256 patterns, minimum p = 1/256);
- family of 8 tests (4 hypotheses × 2 cities), Holm correction, α = 0.05;
- reported for each: mean difference, 95% seed-bootstrap CI, d_z, and the number of seeds in favour.

With Holm over 8 tests, a test can only be supported if almost every seed favours it (8/8, or 7/8 with a small loss). This low power is accepted and disclosed.

A hypothesis is not supported if its Holm-adjusted p ≥ 0.05. A result on one city is not generalised to the other.

## 4. Secondary (descriptive, no correction)
- AV@80%, and AP for global and local anomalies, for every arm.
- Training minutes. A fused arm costs the sum of its two runs.
- FPU vs FPF.
- The min-p arms (MPF, MP, MC). The report must state that `tail` and `oe_max` mirror the injection procedure (amounts 2–5× above the 99.9% quantile; field values copied across departments), so these numbers are not evidence about real fraud.

## 5. Choosing the [UNK] constants (before T2; queue group TU)
- **Grid:** `unk_p` ∈ {0.02, 0.05} × `unk_k` ∈ {2, 5}, on F, with F itself as reference.
- **Data:** exploratory **seed 0** only, with the clean-test data flags, both cities: 10 runs in `results/test2_tuning/`.
- **Rule:** pick the pair with the highest AUPRC (E5–E10, from the run CSVs) averaged over the two cities. Ties go to the smaller `unk_p`, then the smaller `unk_k`.
- The choice is written into §2 and `UNK_CHOSEN` before T2 starts. It does not matter whether the best pair beats the reference; H7 tests that on fresh seeds.

**Outcome of §5 (2026-12-06, 10/10 runs, rc 0; seed 0, AUPRC E5–E10, exploratory):**

| Setting | Chicago | Philadelphia | Mean |
|---|---|---|---|
| p 0.05, k 5 | 0.793 | 0.746 | **0.769 (chosen)** |
| p 0.05, k 2 | 0.775 | 0.754 | 0.765 |
| p 0.02, k 5 | 0.794 | 0.709 | 0.752 |
| p 0.02, k 2 | 0.783 | 0.708 | 0.745 |
| F (no [UNK]) | 0.756 | 0.708 | 0.732 |

## 6. Procedure
1. Implement [UNK] (`train.unk_p`, `train.unk_k`; defaults 0 keep the old model exactly), `train.model_seed_offset`, `src/controltower/fusion.py` and `scripts/test2_stats.py`, with unit tests. Check `test2_stats.py` on seeds 10–17: it must reproduce the exploratory numbers of §1.
2. Run TU and apply §5.
3. Run T2 (64 jobs). The results are not opened until all jobs have finished.
4. Run `scripts/test2_stats.py`. Report all of it, including any unsupported hypothesis.
