# Pre-registration: clean confirmatory test (option B, changelog #61)

Written 2026-12-05, **before** any code for it existed and before any run on seeds 10–17. Background:
`docs/research/` (15-agent investigation; director synthesis). Every choice below is fixed. A change after
the first test run is allowed only to fix a bug. Any such fix triggers a re-run of **all** arms and is disclosed.

## 1. What changes, and why (mechanisms found on the exploratory seeds 0–4)
| Code | Change | Mechanism it addresses |
|---|---|---|
| L1 | **Label-free vocabulary cap**: the Chicago cap no longer keeps anomaly values by label (`payments.encode`). Values outside the cap → `__OTHER__`, whatever their label | Label leak V1 (`payments.py:172`) |
| L2 | **Fresh injection per seed**: the city data (and its 200 injected anomalies) are prepared with the run seed, not always seed 0 | Shared anomaly pool V2 |
| O1 | **Optimizer**: AdamW with decoupled weight decay on all parameters *except* the categorical embeddings; one optimizer per run, its state kept across experiences and restored with the weights on a rollback | Weight decay shrinks embeddings of absent values to 0 (D2) |
| F1 | **Feedback re-rank by reason codes**: a later record's score is multiplied by (1 − γ) only if its top-3 reason-code fields and their values exactly equal those of a confirmed-normal alert. A never-seen value can therefore never be discounted | ε-ball re-rank halves 15–46% of records (D1) |
| G1 | **EWC anchor after the canary**: after a rollback the EWC anchor is reset to the restored weights | Bug V10 |

Unchanged everywhere: model size, mask ratio 0.3, 30 epochs, lr 1e-3, weight decay 1e-5 (now decoupled),
replay 2,000 random, EWC λ = 1e4, gate, canary δ = 0.05, linear_spread scenario, metrics. Vocabulary and amount
scaling stay transductive but label-free (limitation V3, disclosed).

## 2. Arms (cities only; Elliptic is excluded because no claim is made on it)
All arms use L1 + L2. The "old" in a name means the Week 4 optimizer (fresh Adam with L2 weight decay each experience).
| Arm | Name | Definition |
|---|---|---|
| P | `t_periodic` | Fresh model on all past data after E1, E4, E7, E10 (primary baseline) |
| R | `t_replay` | Fine-tuning + random replay, old optimizer |
| RO | `t_replay_opt` | R with O1 |
| E | `t_ewc_replay` | R + EWC, old optimizer |
| EO | `t_ewc_replay_opt` | E with O1 |
| F | `t_full_ewc` | Week 4 system + EWC (gate, ε-ball feedback, canary), old optimizer |
| V2 | `t_ours_v2` | Gate + F1 feedback + canary + EWC + O1 + G1 (**the proposed system**) |
| FZ | `t_frozen` | Fresh model trained on E1 only, never updated |
| CL | `t_chowliu` | Chow–Liu tree likelihood (§5), refit on all records of E1..E_{e−1} before scoring E_e |

Seeds **10–17** (8 seeds), each with its own injection (L2). Philadelphia and Chicago. 9 arms × 2 × 8 = 144 runs.
None of seeds 10–17 has ever been run.

## 3. Hypotheses (per city; unit of analysis = seed; primary metric = AUPRC averaged over E5–E10)
- **H1a (optimizer mechanism):** RO > R (superiority).
- **H1b:** EO > E (superiority).
- **H2 (main, non-inferiority):** V2 is non-inferior to P with margin 0.05 AUPRC: mean(V2 − P) > −0.05.
- **H3 (modules add value on the same base):** V2 > EO (superiority).

Test: one-sided exact paired sign-flip permutation test on the mean seed difference (2⁸ = 256 sign patterns,
minimum p = 1/256). For H2 the differences are shifted by +0.05 before testing. **Family = 8 tests (4 × 2 cities),
Holm correction, α = 0.05.** Reported for each: mean difference, 95% seed-bootstrap CI (10,000 resamples), d_z, and
the number of seeds in favour.

Margin rationale: 0.05 is about twice the seed std of periodic retraining on the exploratory seeds (0.02–0.03)
and about a third of the observed gap (0.14). It was set before any test run.

**Rejection rules:**
- H1a/H1b/H3 are not supported if the Holm-adjusted p ≥ 0.05.
- H2 non-inferiority is not shown if the adjusted p ≥ 0.05. If, in addition, the upper end of the CI of mean(V2 − P) is < −0.05, V2 is called inferior.
- Results on one city are not generalised to the other.

## 4. Secondary (descriptive, no correction)
- AV@80% and Recall@1%.
- AP for global vs local anomalies.
- Training minutes, with periodic reported both with and without its final E10 retrain.
- Rollbacks per run, and labels used by the analyst.
- CL and FZ against every arm.
- F vs V2: the effect of O1 + F1 + G1 together on the full system.

## 5. Chow–Liu baseline (defined here, no variants)
- **Fields:** the categorical codes. Each numerical field is discretised into 20 equal-frequency bins fitted on E1 (values outside → end bins).
- **Fit:** before scoring E_e, on all records of E1..E_{e−1}:
  - pairwise counts with add-α smoothing, α = 1;
  - mutual information;
  - maximum spanning tree (Kruskal), rooted at field 0.
- **Score:** −log p(x) = −log p(x_root) − Σ log p(x_child | x_parent), with p(a | b) = (n_ab + α) / (n_b + α·K_a) and K_a = the field's cardinality. Unseen values get count 0.

## 6. Procedure
1. Implement L1, L2, O1, F1, G1, `frozen`, `chowliu` behind config flags. Defaults keep the Week 4 behaviour, so the old results stay reproducible. Unit tests for each.
2. Smoke run with `--quick` (2 epochs) on **seed 99** to check that every arm completes. Its metrics are not used for any decision.
3. Run the 144 jobs (queue group T). The results are not opened until all jobs have finished.
4. `scripts/clean_test_stats.py` computes §3 and §4 exactly as written here.
5. Report all of it, including any unsupported hypothesis. Seeds 0–4 results remain exploratory.
