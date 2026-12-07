# Research agent 18: statistical and probabilistic scoring (local anomalies, drift-aware thresholds)

Scope: read-only review of `scoring.py`, `stream_baselines.py` (Chow-Liu), `data/payments.py` (injection, label-free cap), `governance.py` (canary), `scripts/run_pipeline.py`, `scripts/clean_test_stats.py`. No repo file edited, no training run.

**Every number marked EXPLORATORY was computed on seeds 10-17, which the team has already seen.** These numbers suggest what to try. They do not confirm anything. A confirmation must pre-register one fixed scorer and run it on new seeds 20-27. Scripts (scratchpad, not repo): `<scratchpad>/research/explore/{stat_scorers2.py, fuse_neural.py, calib.py}`. All of them rebuild the experiences exactly as `run_pipeline.py` does (`build_experiences` + `build_canary`, label-free cache). They assert that the experience indices match the saved `.npz` files and that the re-implemented Chow-Liu reproduces the saved CL scores. Metric: mean AP over E5-E10, computed as `clean_test_stats.py` does (all anomalies / global vs normals / local vs normals).

---

## 0. Diagnosis: why Chow-Liu (and partly the neural model) fail on Chicago

1. **The amount tail is binned away.** Each global anomaly's amount is 2-5x the 99.9% quantile. On seed 10, only 0.02% of normal Chicago records reach the smallest global amount, so amount alone separates the global anomalies almost perfectly. `discrete_fields` cuts amount into 20 equal-frequency bins, so every global anomaly lands in the top bin together with 5% of the normal records. EXPLORATORY: an exact (unbinned) upper-tail p-value of the amount alone gives **global AP 0.874 on Chicago** (CL 0.013, periodic neural 0.438) and 0.756 on Philadelphia.
2. **The label-free cap erases novelty.** In Chicago, every global anomaly's vendor becomes `__OTHER__` (3.7% of normal records are `__OTHER__` too), and 56% of their contract numbers become `__OTHER__` (40% of normal records are). The "never-seen vendor" signal that carries Philadelphia's global AP is gone. The only signals left are the amount and, in 3 of 4 cases, one unseen value in a low-cardinality field (voucher_prefix, check_year or check_month).
3. **Add-1 smoothing with a large child cardinality creates noise.** In Chicago the tree is department -> vendor -> contract -> {voucher_prefix, check_month}, with vendor -> {check_year, amount}. The term `-log((c(par,ch)+1)/(c(par)+K_ch))` with K_contract = 2000 adds up to log(2000/(c+1)), about 7.6 nats, to every **normal** record whose vendor is rare, even when that pair always occurs together. Rare vendors are common in a long-tailed vendor field, so normal records crowd the top of the ranking. EXPLORATORY: replacing add-1 by Dirichlet backoff to the child's marginal (§5) lifts CL on Chicago from 0.190 to 0.557.
4. **A tree sees only 5-6 of the 15-21 pairs.** A local anomaly copies each field from a record of a *different* department. It is therefore detectable on any pair whose two values are individually common but never seen together. Per-pair diagnosis (Chicago seed 10, E10): the pair department x vendor is unseen for 90% of local anomalies and only 0.6% of normal records. But check_year x check_month (AP 0.60) and voucher_prefix x check_year (AP 0.50) are not tree edges.

---

## Ranked proposals

### 1. Min-p (Tippett/Bonferroni) fusion of calibrated component p-values: neural + exact amount tail + co-occurrence. **Rank 1**

**Formula.** For record x in experience E_e, each component k gets an empirical upper-tail p-value against a reference set R (the scored batch itself, or a calibration set, see §4):
`p_k(x) = (#{r in R : s_k(r) >= s_k(x)} + 1) / (|R| + 1)`.
Components:
- s_nn: the model's summed surprisal (unchanged);
- s_tail: `-log((#{past amounts >= x_amt} + 1)/(n + 1))`;
- s_oe: OE_max, see proposal 2.

Final score: `S(x) = -log min_k p_k(x)`. `K * min_k p_k` is a valid p-value under any dependence (Bonferroni). This is Tippett's minimum-p combination.

**Why min-p and not Fisher or a sum.** The two anomaly types are *disjoint* mechanisms: global anomalies have ordinary pairs, and local anomalies have ordinary amounts. Min-p is the "OR" combination, so each record needs evidence from one component only. Fisher's `-2 Σ log p` averages the evidence, so the unremarkable component dilutes the remarkable one. The exploratory runs confirm this: Fisher[tail, OE_max] on Chicago gets local AP 0.349, while min-p gets 0.771.

**EXPLORATORY results** (8 seeds; within-batch rank p-values):

| City / base arm | neural alone | min-p[nn, tail] | min-p[nn, OE] | **min-p[nn, tail, OE]** | min-p[tail, OE], no network |
|---|---|---|---|---|---|
| Chicago, periodic | 0.689 (0.438/0.827) | 0.839 | 0.715 | **0.888 (0.838/0.829)** | 0.862 (0.835/0.771) |
| Chicago, system+EWC (F) | 0.728 (0.577/0.771) | 0.806 | 0.764 | **0.875 (0.829/0.801)** | 0.862 |
| Philadelphia, periodic | 0.740 (0.547/0.755) | 0.740 | 0.739 | **0.790 (0.673/0.717)** | 0.748 (0.675/0.626) |
| Philadelphia, system+EWC (F) | 0.733 (0.658/0.675) | 0.707 | 0.756 | **0.787 (0.698/0.693)** | 0.748 |

Seed sd is 0.02-0.04. The gain is about +0.15 to +0.20 on Chicago and +0.05 on Philadelphia. The fused score beats every single component in both cities. Note: the system+EWC "neural" score is already the feedback-reranked `s_final`.

- **Label-free:** yes. Counts come from unlabelled past experiences, and the p-values come from ranks.
- **CPU cost:** the pair counts take one `np.unique` per field pair: 21-36 pairs over ≤ 80k records, under 1 s per experience. The whole 8-seed, 6-experience exploratory run took about 1-2 minutes per city, and that includes fitting and scoring the calibration records.
- **Risks:**
  - (a) Both the tail and the OE components match how the anomalies were injected (amounts 2-5x q999; fields copied across departments). This is "benchmark matching", and the report must say so.
  - (b) Within-batch ranks are transductive: the reference set holds about 0.2-0.5% unlabelled anomalies. This is harmless for ranking. For thresholds use §4.
  - (c) Bonferroni is conservative as K grows. Keep K = 3 and fix the set in advance.
  - (d) The amount upper tail only. Two-sided would add noise; pre-register one-sided.
- **Implementation sketch:**
  - New `src/controltower/count_scores.py` (~90 lines): a `CountModel(codes, cards, num, fit_idx)` class with `score(idx, loo=False)` returning `{"tail", "oe_max"}`. It reuses `discrete_fields` and the sparse pair-count code already in `chowliu_scores`.
  - `scoring.py`: `minp_fuse(score_dict) -> -log(min_k p_k)` (~15 lines).
  - `run_pipeline.py`: a flag `scoring.fuse_counts: true`. After `s = score_records(...)`, compute the count scores on `past` and fuse them before the feedback rerank (~15 lines).
  - Pre-register: components {nn, tail, OE_max}, Bonferroni min-p, rank p-values on the batch, no tuned constants.

### 2. Pairwise observed-vs-expected co-occurrence score (OE_max) for local anomalies. **Rank 2**

**Formula.** Counts come from the past experiences E_1..E_{e-1} (n records). For each field pair (a, b):
- `E_ab(x) = c_a(x_a) c_b(x_b) / n` is the expected count of the pair under independence;
- `OE_ab(x) = log((E_ab + 1)/(c_ab(x_a, x_b) + 1))`;
- the score is `OE_max(x) = max_{a<b} OE_ab(x)`. A variant `OE_sum+ = Σ max(OE_ab, 0)` is a pseudo-log-likelihood-ratio of the pairwise model against independence.

When a pair is unseen, OE_ab = log(1 + E_ab). The score therefore grows only when **both values are common** and never occur together, which is exactly how the local anomalies are built. The quantity is the smoothed negative PMI scaled to counts. Its key property is that it measures **effect size, not significance**.

Two variants I tried failed, and they show why this matters:
- A Poisson deficit `-log P(Pois(E) <= c)` grows with n on strongly dependent pairs. It scored local AP 0.146 on seed 10.
- A Dirichlet prior centred on independence makes every unseen pair score the same `log((n+β)/β)`. Its max scored local AP 0.005.

**EXPLORATORY (8 seeds):**

| Scorer | Chicago all (global/local) | Philadelphia all (global/local) |
|---|---|---|
| OE_max | 0.544 (0.102/**0.880**) | 0.538 (0.135/0.793) |
| OE_sum+ | 0.487 (0.081/0.787) | 0.500 (0.032/**0.886**) |

For reference, local AP is 0.827 for periodic and 0.771 for system+EWC on Chicago, and 0.755 / 0.675 on Philadelphia. The CL tree reaches 0.332 / 0.681.

- **Label-free:** yes.
- **Cost:** seconds.
- **Risks:**
  - (a) OE_max is a max over 15-28 pairs, so it suffers multiple comparisons: normal records with one rare-but-legitimate pair (a new vendor x check_year) cause false alarms. That is why local AP is not about 1.
  - (b) It is tailored to the injection.
  - (c) Contamination: injected anomalies from E5-E9 enter the past counts once each. That has a negligible effect at these counts.
- **Possible extension (not tested):** Das & Schneider (KDD 2007) score records by the most anomalous low-order attribute *subset*, not by the full likelihood. OE_max is the pairwise case of that idea, so triples are the natural next step.
- **Implementation:** about 20 lines inside `CountModel.score`.

### 3. Exact, unbinned tail p-value for numeric fields (global anomalies). **Rank 3**

**Formula.** `s_tail(x) = -log((#{r in past : amt_r >= amt_x} + 1)/(n + 1))`. It is a conformal-style empirical p-value, with no bins and no Gaussian assumption. On top of proposal 1, it can replace the binned amount term inside Chow-Liu or be added to it ("CL + tail").

**Why it helps.** The neural model sees the amount min-max normalised, while the network's reconstruction and surprisal treat the tail softly, and CL bins it away (§0.1).

**EXPLORATORY:**
- Global AP from the tail alone: 0.874 on Chicago and 0.756 on Philadelphia (periodic: 0.438 / 0.547; system+EWC: 0.577 / 0.658).
- CL + tail: Chicago 0.190 -> 0.685 overall with backoff smoothing (proposal 5).

- **Label-free:** yes.
- **Cost:** one sort per experience.
- **Risk:** it exploits the injection's "amount × 2-5" rule. Real fraud can be small amounts, so this must not be the only global detector.
- **Implementation:** about 5 lines.

### 4. Drift-aware alert thresholds from conformal p-values (leave-one-out for count models). **Rank 4: a threshold and alert-volume tool, not an AUPRC gain**

**Formula** (Bates et al. 2023 conformal outlier p-values). The calibration set C consists of unlabelled past records, scored leave-one-out: for count models, subtract the record itself from every count. This gives exact LOO and so restores exchangeability without a held-out split. Then:
- `p(x) = (#{c in C: s(c) >= s(x)} + 1)/(|C| + 1)`;
- alert if `K · min_k p_k(x) <= α`;
- or apply Benjamini-Hochberg to the conformal p-values, for marginal FDR control as in Bates et al.

**Under drift:**
- Weighted conformal (Tibshirani et al. 2019) reweights the calibration records by an estimated density ratio w(x) = P_test(x)/P_cal(x). A department-mix ratio is the natural choice here, since drift in this benchmark is a change of department proportions (the target department decays): `w(dept) = share_test(dept)/share_cal(dept)`.
- Adaptive conformal inference (Gibbs & Candès 2021) updates α_t online, `α_{t+1} = α_t + γ(α - err_t)`, where err_t is the realised false-alert rate measured on analyst-confirmed normal records. This fits the existing M4 feedback loop.

**EXPLORATORY** (4 seeds; α = 0.01; Bonferroni min-p over {tail, OE_max}):

| | FPR on normal records, E2-E10 | Recall on anomalies |
|---|---|---|
| Chicago | 0.0079-0.0104 | 0.93-0.99 |
| Philadelphia | 0.0060-0.0102 | 0.88-0.96 |

The false-positive rate stays at or below the nominal 1% in every experience. For comparison, Chicago periodic R@1% is 0.78. A sliding window of the last 2 experiences as calibration was *more* conservative (FPR 0.005-0.010) and did not raise recall. In this benchmark, all-past calibration already holds the nominal level. Weighted conformal or ACI matters only if the normal records really drift. In this benchmark the drift is mostly a change of department mix, and the LOO counts absorb it.

- **Label-free:** the threshold is. ACI needs the confirmed-normal feedback the system already collects.
- **Cost:** scoring |C| ≤ 80k records costs seconds for the count models. For the neural score, use the 500 canary-good records held out of E1 as C. They are truly held out, but stale, which is where weighting helps. Resolution 1/501 is enough at α = 0.01.
- **Risk:** the guarantee is marginal and requires exchangeability (or a correct weighting); the conformal p-values of different test points are positively dependent (Bates et al.).
- **Implementation:** `scoring.py: conformal_pvalues(cal_scores, test_scores)` (~10 lines). In `governance.py`/`feedback.py`, replace the fixed 1% budget with `alert = p_bonf <= α` and report the realised alert volume (~20 lines).

### 5. Chow-Liu repair: Dirichlet backoff smoothing (hierarchical Dirichlet / Pitman-Yor), exact tail, optional mixture of trees. **Rank 5: mixed**

**Formula.** `p(ch | par) = (c(par, ch) + β p̂(ch)) / (c(par) + β)`, with `p̂(ch) = (c(ch)+1)/(n+K_ch)` and β = 10. This is MacKay & Peto's hierarchical Dirichlet backoff. Teh's (2006) Pitman-Yor version adds a discount d (`(max(c-d, 0) + (β + d t) p̂)/(c(par) + β)`), which suits power-law vendor fields.

**EXPLORATORY CL AUPRC:**

| Variant | Chicago | Philadelphia |
|---|---|---|
| CL add-1 (current) | 0.190 | 0.720 |
| CL backoff | 0.557 | 0.507 |
| CL backoff + tail | 0.685 | 0.617 |

The fix helps Chicago and hurts Philadelphia, so β is not portable and would need tuning. That is a risk on seen seeds.

A mixture of trees (Meila & Jordan 2000), fitted by EM, could cover more pairs, but it costs more and the pairwise OE score already covers all pairs. Recommendation: keep the CL baseline as pre-registered, and at most report "CL + tail" as a diagnostic.

### Not ranked or not recommended

- **Department-conditional naive-Bayes ratio** (`Σ_j -log p(x_j|dept)/p(x_j)` with backoff). EXPLORATORY: Chicago 0.424 (local 0.605), Philadelphia 0.262. It is weaker than OE because local anomalies also break pairs that do not involve the department.
- **Latent-space density** (Mahalanobis or GMM on the 32-d z of `masked.py`; Lee et al. 2018). Not tested: no saved z or checkpoints were used. `scoring.latent_distance` (kNN) already exists. It could be a fourth min-p component, but I expect it to overlap with s_nn. Low priority.

---

## Suggested pre-registration for seeds 20-27

- **Arm "P + counts":** min-p[nn, tail, OE_max] on the periodic score. **Arm "F + counts":** the same on the system+EWC score. **Arm "counts only":** min-p[tail, OE_max], a no-network baseline that is far cheaper than any neural arm.
- No tuned constants.
- **Hypothesis:** AUPRC gain over the respective base arm > 0, on both cities. Holm correction as in the existing protocol.
- Report conformal FPR and recall at α = 0.01 as secondary.
- State that the tail and OE components are aligned with how the anomalies were injected.

## References (checked via web search, 2026-12-06)

- C. K. Chow, C. N. Liu (1968). Approximating discrete probability distributions with dependence trees. IEEE Trans. Inf. Theory 14(3):462-467. https://doi.org/10.1109/TIT.1968.1054142
- K. Das, J. Schneider (2007). Detecting anomalous records in categorical datasets. KDD '07, 220-229. https://doi.org/10.1145/1281192.1281219
- L. Akoglu, H. Tong, J. Vreeken, C. Faloutsos (2012). Fast and reliable anomaly detection in categorical data (CompreX). CIKM '12, 415-424. https://doi.org/10.1145/2396761.2396816
- M. Meila, M. I. Jordan (2000). Learning with mixtures of trees. JMLR 1:1-48. https://www.jmlr.org/papers/v1/meila00a.html
- D. J. C. MacKay, L. C. B. Peto (1995). A hierarchical Dirichlet language model. Natural Language Engineering 1(3):289-307. https://doi.org/10.1017/S1351324900000218
- Y. W. Teh (2006). A hierarchical Bayesian language model based on Pitman-Yor processes. COLING/ACL 2006, 985-992. https://aclanthology.org/P06-1124/
- R. J. Tibshirani, R. F. Barber, E. Candès, A. Ramdas (2019). Conformal prediction under covariate shift. NeurIPS 2019. https://arxiv.org/abs/1904.06019
- I. Gibbs, E. Candès (2021). Adaptive conformal inference under distribution shift. NeurIPS 2021. https://arxiv.org/abs/2106.00170
- S. Bates, E. Candès, L. Lei, Y. Romano, M. Sesia (2023). Testing for outliers with conformal p-values. Ann. Statist. 51(1):149-178. https://doi.org/10.1214/22-AOS2244
- V. Vovk, R. Wang (2020). Combining p-values via averaging. Biometrika 107(4):791-808. https://arxiv.org/abs/1212.4966 (background on valid p-value merging; Bonferroni min-p is the simple valid case)
- K. Lee, K. Lee, H. Lee, J. Shin (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks (Mahalanobis). NeurIPS 2018. https://arxiv.org/abs/1807.03888
- L. H. C. Tippett (1931), *The Methods of Statistics*, and R. A. Fisher (1932), *Statistical Methods for Research Workers*: the classical min-p and product-of-p combination rules. Not checked online; standard textbook attribution.
