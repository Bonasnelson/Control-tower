# 12 — Evaluation and statistical validation (Research Agent 12)

Scope: leakage/validity audit, statistical power on the existing `results/final/` CSVs, validation design for a
fresh test, pre-registration template. Read-only. All numbers below are **this project's results**, recomputed
by `scratchpad/research/r12/stats.py` and `r12/check.py` (output in `r12/stats_out.txt`) from the per-run CSVs,
with the same aggregation as `scripts/make_tables.py` (scored experiences = `experience >= 2 & n_fraud > 0`,
i.e. E5–E10 on the cities, E2–E10 on Elliptic; per-run mean, then over seeds). They reproduce the report
(e.g. `full` Phil AUPRC 0.62, Chic 0.79). No literature is cited, so nothing needed web verification.

---------------------------------------------------------------------------------------------------------------

## 1. Leakage and validity audit

Severity: **H** = can change a headline conclusion or a claim in the report; **M** = biases a number or a
comparison, must be disclosed; **L** = cosmetic / documentation.

| # | Sev | Issue | Evidence (file:function) | Who it favours | Action |
|---|---|---|---|---|---|
| A1 | **H** | **The injected anomalies are the same 200 records in every seed.** `load_dataset` calls `load_or_prepare(name, root, seed=0)`: the injection RNG is always seed 0 (`prepare_city` → `inject_anomalies`). The run seed only permutes the pools in `build_experiences` (which normal records land in which experience, U[0.9,1] department shares, which 60+60 anomalies enter E5–E10 and in which order) and the canary/model RNG. Report l.638 ("the seed sets the random draws of the stream, the canary set and the model") is accurate; the brief's "a seed changes the injected-anomaly draws" is **not** (it changes their *placement*, not the anomalies). | `scripts/run_pipeline.py::load_dataset`; `data/payments.py::load_or_prepare` | nobody directly; it shrinks the effective sample size | State in §4: "all seeds share one set of 100 global + 100 local injected anomalies; seeds vary their placement". Any two seeds share in expectation 120·120/200 = **72 of 120 test anomalies (60 %)**, so the 5 seeds are not 5 independent samples of anomalies. |
| A2 | **H** | **Canary known-bad set = the remaining 80 records of the same anomaly pool.** Per seed 120 pool records enter the stream and the 80 unused ones form the canary (`build_canary`, "unused known-fraud records"). Within a run they are disjoint from the test anomalies (no record-level leak), but they are i.i.d. draws from the *same generator, same templates, same 200-record pool*; across seeds a canary record of one seed is a test record of another. Rollback is therefore model selection on a held-out sample of the test distribution — an oracle-quality validation set that a real auditor would not have. | `governance.py::build_canary` | the canary module (ablation 8 "most useful module"), `full` rows | Disclose: "the canary set is drawn from the same synthetic generator as the evaluated anomalies; the rollback benefit is an upper bound for a canary of the same fraud type". Do not generalise the rollback result to unseen fraud types. |
| A3 | M | **Simulated analyst = perfect, noise-free oracle** reading `labels` (feedback verdicts; gate confirmation `labels[new_idx[above]]==1).mean() < confirm_max_fraud`). Verdicts act only from the next experience (correct delay). In the final runs every `regime_change` was `gate_confirmed=True` (22 Phil / 45 Chic / 30 Ell), so the oracle never changed a gate decision; the feedback oracle does affect results. | `feedback.py::review`; `drift.py::assess` l.245 | `full`, `full_ewc` | Disclose as "perfect analyst, 1 % budget, one-experience delay". Optional sensitivity (future work): flip 10–20 % of verdicts. |
| A4 | M | **Transductive preprocessing on the cities.** Vocabulary (`sorted(col.unique())`) and min-max ranges are fitted on the *whole* table, including all 10 experiences and the injected anomalies. Consequences: (a) the masked model's softmax has output classes for values that first appear in future experiences / only in anomalies (never a positive target → very low p → high surprisal; a deployed system would need an OOV rule); (b) global-anomaly amounts (2–5× the 99.9 % quantile) set the min-max upper bound, compressing normal amounts towards 0. Elliptic is clean (E1-only standardisation, `elliptic_adapter.to_tabular`). | `data/payments.py::encode` | all neural methods equally; inflates absolute numbers, not the ranking among neural methods | Disclose in Datasets; future work: fit vocab/scaling on E1, map unseen values to an `<UNK>` code. |
| A5 | M | **Chicago `max_vocab=2000` treats anomalies asymmetrically.** Rare *normal* values are merged into `__OTHER__` (a frequent, well-trained code), while every value occurring in an injected anomaly is force-kept as its own code ("anomaly-specific values are always kept"). Local anomalies copy values from real records, so a rare-but-normal value gets its own, barely trained code only when an anomaly happens to use it. This makes local anomalies easier to flag than equally rare normal records. Philadelphia has `max_vocab: null` (no effect). | `encode`, `configs/chicago.yaml` | all neural methods on Chicago, and part of why Chicago AUPRC (0.89–0.94) is higher than Phil | Disclose; fix in a future version by building the keep-set from normal records only. |
| A6 | M | **XGBoost: integer codes are alphabetical, so all 100 `GLOBAL ANOMALY VENDOR ####` codes form one contiguous block** (likewise `GLOBAL_RARE_<field>_####`). A tree split learned on the anomalies of E5..E_{e−1} therefore also catches *unseen* future anomaly vendors — an encoding artefact, not generalisation. XGBoost also receives **all** past labels (100 % labelling) while our system uses 1 % alert verdicts. | `stream_baselines.py::raw_features, xgboost_scores`; `encode` | XGBoost AUPRC on the cities | State both in the baseline description; XGBoost is a label-rich reference, not a like-for-like competitor. |
| A7 | M | **XGBoost AV@80% (24.6 % / 19.1 %) is dominated by a degenerate E5.** In E5 no fraud label has been seen, scores are all 0; `alert_volume` breaks ties with a stable sort by position, and the injected anomalies have the **largest indices** (appended after the real records), so the tie-break places them last → AV = 100 % in E5 for every seed. E6–E10 mean AV: Chicago ≈ 2.9 %, Philadelphia ≈ 9.5 %. A random tie-break would give ≈ 80 % (chance), not 100 %. The same position-based tie-break also affects any method with ties (Recall@1 % uses an unstable `argsort`). | `stream_baselines.py::alert_volume`; per-experience XGB AV: Phil 1.00/0.31/0.07/0.08/0.01/0.01, Chic 1.00/0.12/0.004/0.003/0.012/0.005 | against XGBoost | Report XGB AV with E5 excluded (or "n/a until first label"), or use random/mid-rank tie-breaking. |
| A8 | M | **Training-cost comparison depends on counting the E10 update, which no reported metric uses.** Periodic retraining's most expensive retrain (all data, after E10) is ~40 % of its time. Mean minutes, all updates vs. excluding E10: Phil periodic 29.6 → **17.1**, ours 16.3 → 15.4, ours+EWC 23.2 → **21.4**; Chic periodic 23.7 → **13.8**, ours 13.1 → 12.3, ours+EWC 18.8 → **17.5**. Report l.130 ("although it trains about twice as long") and l.749–751 ("costs about half … with EWC about three quarters") hold only under the full-10-update accounting. Counting E10 is defensible as amortised deployment cost (it would serve E11), but it then favours a 10-experience horizon chosen by design. Times also include CPU contention between parallel runs. | `results/final/*` `train_seconds` | `full`, `full_ewc` | **Reject the unqualified cost claim.** Report both accountings, or say "comparable cost when only updates that affect the evaluated experiences are counted". |
| A9 | M | **AV@80 % is saturated on Chicago.** With 20 anomalies per experience, 80 % recall needs 16 hits; E5–E10 sizes 9,104 → 4,368 give a floor of ≈ 0.27 %. Cells at the floor: full_ewc 40 %, periodic 47 %, JEL 40 %, ewc_replay 23 %. The Chicago AV "tie" between ours+EWC and periodic (paired diff 0.0) is a ceiling effect, not evidence of equivalence. | per-experience CSV rows | – | Do not use Chicago AV to rank the top methods; AUPRC (or Recall@1 %) is the discriminating metric there. |
| A10 | M | **Post-hoc variant on contaminated seeds.** `full_ewc` was added after the main results (changelog #59), motivated by ablation 4 on seeds 0–2; its seeds 0–2 equal `ewc1e4` exactly (#60). 3 of its 5 seeds are the selection data. Already labelled post hoc in the report — keep it that way; it cannot be a confirmatory result. | `docs/plan_changelog.md` #59–#60 | `full_ewc` | Confirm only on the fresh test in §3. |
| A11 | L | **Seeds on Elliptic vary only model init and canary.** The experiences are identical across seeds (`n` per experience has 1 unique value), so the Elliptic ± std is pure optimisation noise, not data variability. | `load_dataset` (Elliptic branch) | – | Say so in the caption. |
| A12 | L | **Cities have no real temporal order.** Department pools are shuffled before slicing; "time" is only the target-department decay and the U[0.9,1] shares. A temporal hold-out on the cities therefore tests nothing temporal. | `build_experiences` | – | Mention; reserve temporal claims for Elliptic. |
| A13 | L | Metrics: per-experience AUPRC (`average_precision_score`, ties = one threshold, fine), Recall@1 % over **all** scored rows (Elliptic: including unknown labels; AUPRC on labelled rows only — different denominators, documented), AV@80 %; each run = unweighted mean over scored experiences, then mean ± sd (ddof=1) over seeds. Chance AUPRC = fraud share per experience averaged the same way (correct expectation for random ranking); chance AV = 0.8 (correct in expectation). `make_tables.py` docstring says "E2–E10" but the `n_fraud > 0` filter makes it E5–E10 on the cities (captions correct after #58). | `metrics.py`, `elliptic_adapter.evaluate_labelled`, `make_tables.py::summarise_run, chance_levels` | – | OK; fix docstring. |
| A14 | ✔ | **Baselines get identical streams.** `build_experiences` and `build_canary` use `default_rng(seed)` independently of the regime, and the canary records are removed from E1 for every regime; baselines run `--variant off` (canary measured, never rolls back). Periodic = fresh model after E1, E4, E7, E10 (`e % 3 == 0`). XGBoost uses labels of E1..E_{e−1} only (correct one-experience delay); IF fits on E1..E_{e−1}. Scoring is predict-then-learn for all. No record-level train/test leak found. | `run_pipeline.py::run_seed`, `stream_baselines.py` | – | None. |

Net: no record-level leakage of test labels into training. The validity problems are (i) one fixed anomaly pool
reused by every seed and by the canary (A1, A2), (ii) transductive/asymmetric encoding (A4–A6), and (iii) three
reporting artefacts that change readings of the tables (A7 XGB AV, A8 cost, A9 Chicago AV ceiling).

---------------------------------------------------------------------------------------------------------------

## 2. Statistical power on the existing runs (exploratory only — seeds 0–4 are contaminated)

Unit = seed (one stream realisation; experiences inside a seed share the model state and are correlated).
Per-seed paired difference d_s = mean over scored experiences of (A − B). Positive AUPRC diff = A better;
positive AV diff = A worse.

**Attainable significance.** Exact sign-flip / Wilcoxon signed-rank, two-sided: p_min = 2/2ⁿ →
n=3: 0.25; n=5: **0.0625**; n=6: 0.031; n=8: 0.0078; n=10: 0.002. One-sided: half of that (n=5: 0.031).
With Holm over m tests the first step needs p ≤ 0.05/m: for m = 4, n = 6 (0.031) **fails** and n = 8 (0.0078)
passes; for m = 6, n = 8 just passes (0.0078 < 0.0083). So **no non-parametric test on 5 seeds can reach 0.05
two-sided, and the 3-seed ablations can never reach significance (p ≥ 0.25).** A paired t-test can go lower but
rests on normality of 5 values.

**Key comparisons (cities; AUPRC; mean d, per-seed values, seed-level bootstrap 95 % CI, hierarchical
(seed → experience) bootstrap 95 % CI, Cohen's d_z, exact Wilcoxon p, paired t p):**

| Comparison | Data | per-seed d | mean d | seed-boot CI | hier-boot CI | d_z | Wilcoxon p | t p |
|---|---|---|---|---|---|---|---|---|
| ours − periodic | Phil | −.10 −.16 −.18 −.16 −.11 | −0.141 | [−.165, −.115] | [−.183, −.099] | −4.3 | 0.0625 | 0.0006 |
| ours − periodic | Chic | −.14 −.08 −.16 −.20 −.21 | −0.156 | [−.192, −.112] | [−.204, −.105] | −3.0 | 0.0625 | 0.0025 |
| ours+EWC − periodic | Phil | −.02 +.01 −.06 −.06 −.06 | −0.038 | [−.060, −.011] | [−.078, +.002] | −1.2 | 0.125 | 0.052 |
| ours+EWC − periodic | Chic | −.05 −.09 −.06 −.03 −.03 | −0.053 | [−.073, −.036] | [−.082, −.026] | −2.2 | 0.0625 | 0.008 |
| ours+EWC − EWC+replay | Phil | +.08 +.03 +.02 +.06 −.01 | +0.038 | [+.013, +.066] | [+.002, +.076] | +1.1 | 0.125 | 0.071 |
| ours+EWC − EWC+replay | Chic | +.00 −.03 −.02 −.04 +.05 | −0.008 | [−.032, +.021] | [−.040, +.028] | −0.2 | 0.81 | 0.62 |
| ours − FT+replay (v1) | Phil | +.04 +.05 −.01 +.04 +.14 | +0.052 | [+.014, +.098] | [+.009, +.102] | +1.0 | 0.125 | 0.092 |
| ours − FT+replay (v1) | Chic | +.09 +.09 +.05 +.02 +.01 | +0.050 | [+.020, +.081] | [+.009, +.096] | +1.3 | 0.0625 | 0.043 |

AV@80 % (percentage points): ours − periodic Phil +0.6 (5/5 seeds worse), Chic +0.6 (5/5); ours+EWC − periodic
Phil +0.2 (4/5 worse), Chic 0.0 (ceiling, A9); ours+EWC − EWC+replay Phil −0.0, Chic −0.0.
Elliptic: every difference ≤ 0.004 AUPRC with all methods below chance (0.128) — practically null; exclude
Elliptic from confirmatory tests.

Readings (exploratory): (1) "ours is below periodic retraining" is the most robust finding (5/5 seeds, large d_z,
both bootstraps exclude 0) — the negative result is credible. (2) "ours+EWC is below periodic" on AUPRC: Chicago
consistently (5/5), Philadelphia 4/5 with the hierarchical CI touching 0. (3) "the modules add on top of
EWC+replay": Philadelphia +0.04 (4/5 seeds), Chicago null — **not established**. (4) Variance: on Philadelphia the
within-seed sd across experiences (0.10) is 4× the between-seed sd of run means (0.025), so per-experience AUPRC
with 20 positives is noisy; averaging over 6 experiences is what makes run means stable.

**Proposed protocol (for the report now, and for the fresh test):**
1. Unit of analysis = seed (stream realisation). Report the per-seed paired differences themselves (5 numbers) —
   with n ≤ 8 a dot plot of d_s is more honest than any p-value.
2. Interval: paired seed-level percentile bootstrap (10,000 resamples) as primary; hierarchical bootstrap
   (resample seeds, then experiences within seed) as a sensitivity check that also reflects the 20-positive noise.
   Do **not** treat seed × experience cells as independent (pseudo-replication; would give n = 30 and fake power).
3. Effect sizes: mean paired difference in metric units (primary), d_z, and "seeds in which A beats B" (k/n).
4. Test: exact one-sided sign-flip (permutation) test on d_s for pre-registered directional hypotheses; Holm
   across the confirmatory family (cities × comparisons); everything else labelled exploratory, no p-values.
5. Report Chicago AV only with the floor (≈ 0.27 %) and the share of cells at the floor.

---------------------------------------------------------------------------------------------------------------

## 3. Validation design — what a fresh test can and cannot claim

What a run seed randomises: normal-record → experience assignment, department shares, which 120 of the 200
anomalies enter E5–E10 and where, the canary sample, model init and minibatch order. What it does **not**:
the 200 anomaly records (injection seed 0), the normal population, the vocabulary/scaling, all hyper-parameters,
the scenario, the city.

| Option | Cost (CPU) | Valid? | Can claim | Cannot claim |
|---|---|---|---|---|
| **V1. Seeds 5–7** (same data, same anomalies) | 3 methods × 2 cities × 3 seeds = 18 runs ≈ 2 h | Untouched realisations of the *same* generator; anomalies 60 % shared with seeds 0–4 (A1) | Replication of the post-hoc `full_ewc` vs X ranking on new stream placements / inits | Significance (n=3: p ≥ 0.25 two-sided); generalisation to new anomaly instances; anything about other data. **Insufficient alone.** |
| **V2. Fresh test seeds 10–17 run once, with a fresh injection seed per run** (`prepare_city(..., seed=s)`; the cache `data/processed/<city>_seed<s>.npz` already supports it — needs a small `--data-seed` flag in the runner, a Phase-3 code change) | 3 methods × 2 cities × 8 seeds = 48 runs ≈ 5–6 h (brief: ~7 min/run-equivalent at 4 parallel) | **Best available.** New anomaly records from the same rules, new placements, never inspected; n = 8 allows p = 0.0078 two-sided, passes Holm for ≤ 6 tests | "Under this synthetic injection design and these two cities, method A's AUPRC is within/below margin of B" with a confirmatory test | Real fraud; other anomaly *types*; other organisations; the normal records are still the ones inspected during development |
| V2-lite: n = 6 fresh seeds | 36 runs ≈ 4 h | As V2 | One confirmatory test per city with one-sided p (min 0.016), or 2 tests two-sided without Holm | Holm over 4 tests two-sided (0.031 > 0.0125) |
| **V3. Other scenarios** (`linear`, `exponential`, `instant`, `full` in `configs/scenarios/`) | per scenario ≈ 1 full pass | Robustness to a different *normal-drift schedule* (target-department decay). As shipped they put anomalies only in E10 (10+10), so one scored experience with 20 positives → very noisy, and gate/feedback/canary have nothing to act on earlier; a `*_spread` variant (new YAML) would be needed | "Ranking holds under instant/exponential decay" (robustness, secondary) | Anomaly-type generalisation; a fair test of M3/M4 with the E10-only scenarios |
| V4. Leave-one-city-out selection | 0 extra (re-analysis) | **Not clean now**: both cities were inspected and EWC was chosen from both. Valid only if declared before data is seen | Future protocol: select on Phil, test once on Chicago | Retroactive confirmation |
| V5. Temporal hold-out (select on E5–E7, test on E8–E10) | 0 extra | Not clean (all already seen); on cities "time" is synthetic (A12) | Elliptic-only, future work | Anything confirmatory now |
| V6. Elliptic | – | Already inspected; method below chance; seeds vary only init (A11) | Reported negative result | Confirmation of any ranking |

**Recommendation:** run V2 (n = 8; V2-lite n = 6 if time is short) once, after freezing the code and the
pre-registration below; treat seeds 0–4 as development data and say so. V3 with a `instant_spread` scenario is a
reasonable secondary robustness check if a second overnight slot exists.

---------------------------------------------------------------------------------------------------------------

## 4. Minimal pre-registration template (fill in and commit **before** the first fresh run)

```
PRE-REGISTRATION — Control Tower fresh test            date/commit: ________  (git hash of frozen code)
Data:        philadelphia, chicago; scenario linear_spread; injection seed = run seed
Seeds:       10,11,12,13,14,15,16,17 (each run exactly once; no reruns except for crashes, logged)
Methods:     A = full_ewc (λ=1e4, all other values as configs at <hash>);
             B1 = quarterly (periodic retraining);  B2 = ewc_replay
Frozen:      every value in configs/pipeline.yaml, configs/train.yaml, scenario YAML; make_tables.py at <hash>
Primary metric:   per-seed mean AUPRC over E5–E10 (unit = seed), paired A − B.
Secondary:        Recall@1%; AV@80% (Philadelphia only; Chicago reported with floor, not tested);
                  training minutes under both accountings (with / without E10 update).
Confirmatory hypotheses (family of 4, Holm, α = 0.05, exact one-sided sign-flip test, n = 8):
  H1 (Phil), H2 (Chic): non-inferiority of A vs B1: mean(A − B1) > −m,  m = 0.05 AUPRC
  H3 (Phil), H4 (Chic): superiority of A vs B2: mean(A − B2) > 0
Margin rationale: m = 0.05 is the smallest AUPRC change we consider operationally relevant
  (≈ one of 20 anomalies per experience moving from the top ranks below the 1% budget) and is
  ~2× the between-seed sd of run means seen in development (0.025–0.035). Set before any fresh run.
Success: H_k supported iff Holm-adjusted p < 0.05 AND the seed-bootstrap 95% CI lies entirely on the
  favourable side (above −m for H1/H2, above 0 for H3/H4).
Rejection: any H_k not meeting this is reported as "not supported", with the CI. No re-analysis with
  other metrics, seeds, experiences, or margins is reported as confirmatory.
Reported regardless of outcome: per-seed differences (dot plot), seed and hierarchical bootstrap CIs,
  d_z, k/8 seeds favouring A, all runs including failures.
Deviations: any change after this date is logged in docs/plan_changelog.md and the affected result is
  labelled exploratory.
```

Expectation (from the contaminated data, not a prediction to rely on): current point estimates of A − B1
(−0.038 Phil, −0.053 Chic) sit at or beyond the 0.05 margin, so H1/H2 may well fail; H4 is likely null.
Pre-registering exactly that risk is the point: a failed confirmatory test is still a reportable result.

---------------------------------------------------------------------------------------------------------------

## 5. Claims I reject or require to be qualified (authority: evaluation specialist)

1. **Cost claim (report l.130, l.749–751)** — "periodic trains about twice as long / ours+EWC costs three
   quarters" — reject unqualified; excluding the E10 update periodic is cheaper than ours+EWC (17.1 vs 21.4 min
   Phil; 13.8 vs 17.5 Chic). Report both accountings and the CPU-contention caveat.
2. **"Ours+EWC ties periodic on Chicago AV"** — qualify: AV is at its floor in ~40–47 % of cells (A9); AUPRC shows
   ours+EWC lower in 5/5 seeds (−0.053).
3. **XGBoost AV 24.6 % / 19.1 %** — qualify: driven by the label-free E5 scored with a pessimistic tie-break
   (A7); also label-rich and helped by the contiguous anomaly codes (A6).
4. **"Canary rollback is the most useful module"** — qualify: the canary is drawn from the same anomaly pool as
   the test anomalies (A2), and the ablation has 3 seeds (p ≥ 0.25 for any exact test).
5. **"Modules add on top of EWC+replay"** — not established (Phil +0.04, 4/5 seeds; Chic −0.01).
6. Any p-value or "significant" on seeds 0–4 or the 3-seed ablations — reject; describe as exploratory.

Scripts: `<scratchpad>\research\r12\stats.py`,
`...\r12\check.py`; output `...\r12\stats_out.txt`.
