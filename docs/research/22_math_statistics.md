# Research agent 22: statistics and probability methods (EVT thresholds, multiple testing, anytime-valid monitoring)

Role: mathematical statistician. Nothing in the repo was edited. No training was run, and run_queue.py / run_pipeline.py were not started. Nothing from seeds 20-27, results/clean_test2/ or results/test2_tuning/ was read.

**Data used:** only the saved scores in `results/clean_test/scores/*.npz` (seeds 10-17, E2-E10) for the arms `t_periodic` (P) and `t_full_ewc` (F), plus the Fisher fusion of the two (report 16). Labels come from `load_or_prepare(..., label_free=True).group >= 1000`.

**Status of the numbers:** **all of them are EXPLORATORY**. These seeds have already been seen, and the rules were chosen after looking at them.

**Scripts** (scratchpad, not the repo; run with OMP_NUM_THREADS=1, about 1 min each):
- `<scratchpad>/research/evt22.py`: POT/SPOT, BH and department empirical-Bayes normalisation.
- `<scratchpad>/research/evt22b.py`: grid over q.
- `<scratchpad>/research/prev22.py`: SPOT fitted on the previous experience.
- `<scratchpad>/research/lr22.py`: likelihood-ratio combiner trained on feedback.

**Not repeated from earlier reports:** conformal rank p-values, Fisher and min-p fusion, amount tail, OE pairs, MMD+ADWIN, EWC/replay, weighted conformal and ACI (reports 16, 18). Report 05 only *mentioned* SPOT and was not tested; it is tested here.

## 0. Key mathematical observation (it applies to every method below)

1. **Rank p-values computed inside a batch cannot support an alert volume.** Let the batch be its own reference, with p_i = rank_i/(n+1). Then the sorted p-values are exactly k/(n+1). BH at level q rejects k only if k/(n+1) ≤ qk/n, which never happens for q < 1.
   - So a principled number of alerts *needs a model of the null tail*, which is EVT, or an *external* calibration set.
   - Ranking metrics such as AUPRC do not change under any monotone map (report 16). Every method in Ranks 1-3 therefore changes **how many** records are alerted and **what an alert means**. None of them changes the ranking.
2. **The evidence is in the "rare and weak" regime.** Each experience holds 20 anomalies among n ≈ 4.4k-9.3k records.
   - With a GPD fitted to the batch tail, only **1.6-3.5 %** of anomalies get a tail p-value below 1e-4 (EXPLORATORY, P / F / Fisher, both cities).
   - The anomalies sit at the top of the ranking (AP 0.69-0.83), but they are **not** more extreme than the fitted tail of the normal records predicts.
   - This decides what can be claimed. Section 3 explains why FDR control yields almost no alerts.

---

## Rank 1: Peaks-over-threshold (GPD) alert threshold with a fixed false-alarm risk q (SPOT/DSPOT), replacing the fixed top-1 % budget

**Math.**
- **Pickands-Balkema-de Haan theorem.** For a high threshold u, the excesses Y = S - u given S > u are approximately GPD(ξ, σ):
  `P(S > u + y | S > u) ≈ (1 + ξy/σ)^(-1/ξ)`.
- **Fit.** Take u as the 95 % quantile of the scores. Fit (ξ̂, σ̂) by maximum likelihood on the N_u exceedances.
- **Tail p-value of a record:** `p(s) = (N_u/n)(1 + ξ̂(s-u)/σ̂)^(-1/ξ̂)` for s > u.
- **Alert threshold at risk q** (Siffer et al. 2017, eq. for z_q): `z_q = u + (σ̂/ξ̂)[(qn/N_u)^(-ξ̂) - 1]`.
- **DSPOT for drift:** fit on the residuals s_t - μ_t, where μ_t is a moving mean of recent scores.
- **What q means:** the expected number of false alerts per experience is n·q. This is the per-family error rate (PFER), and the analyst workload follows from it directly.

**What it fixes here.**
- **The fixed 1 % budget makes 64-70 alerts per experience whatever the content of the batch.** EXPLORATORY: 70-74 % of them are false (FDP 0.70-0.74 for P, F and Fisher in both cities), and the budget still produces about 94 alerts in the anomaly-free experiences E2-E4.
- **SPOT replaces the budget with a risk level that has a meaning,** plus a per-record tail probability for the analyst UI ("1 in 20,000 under normal operation").
- **EVT extrapolates below 1/N_u.** The empirical quantile cannot go that far.

**EXPLORATORY results** (mean per experience over seeds 10-17; GPD fitted on the batch itself):

| Rule | Phase | Alerts/exp (P / F / Fisher), Phila | Recall | FDP | Chicago alerts | Recall | FDP |
|---|---|---|---|---|---|---|---|
| top-1 % (current) | E5-E10 | 70 / 70 / 70 | 0.96 / 0.88 / 0.95 | 0.71 / 0.73 / 0.71 | 64 / 64 / 64 | 0.78 / 0.84 / 0.88 | 0.74 / 0.72 / 0.70 |
| SPOT q = 5e-3 | E5-E10 | 37 / 33 / 34 | 0.82 / 0.78 / 0.89 | 0.51 / 0.49 / 0.45 | 29 / 28 / 29 | 0.70 / 0.76 / 0.82 | 0.50 / 0.41 / 0.39 |
| SPOT q = 2e-3 | E5-E10 | 13 / 15 / 15 | 0.51 / 0.57 / 0.62 | 0.21 / 0.22 / 0.17 | 13 / 15 / 16 | 0.52 / 0.60 / 0.68 | 0.15 / 0.19 / 0.13 |
| SPOT q = 1e-3 | E5-E10 | 7 / 8 / 8 | 0.33 / 0.37 / 0.38 | 0.07 / 0.09 / 0.05 | 8 / 9 / 10 | 0.38 / 0.42 / 0.45 | 0.04 / 0.10 / 0.05 |
| SPOT q = 1e-3 | E2-E4 (normals only; nominal n·q ≈ 9.3-9.4) | 7.5 / 9.1 / 9.6 | - | all false | 8.0 / 8.6 / 9.1 | - | all false |

**How to read the table.**
- **On the anomaly-free experiences E2-E4, the realised false alerts are close to the nominal n·q** (7.5-9.6 vs 9.3-9.4). The GPD tail fits, with ξ̂ median 0.01-0.25.
- **Fisher(P, F) with SPOT at q = 5e-3 matches the recall of top-1 % at half the alerts.** On Chicago it gives recall 0.82 with 29 alerts, against 0.88 with 64 alerts for top-1 %. On Philadelphia it gives 0.89 with 34 alerts against 0.95 with 70.
- This is a better trade-off on the alert-volume / recall curve. It is **not** a strict win.

**Honest caveat: in which mode is SPOT really new?**
- **Same-batch fitting.** When the GPD is fitted on the same batch, SPOT acts as an adaptive quantile of about n·q records. The real new content is the calibrated tail probability and the meaning of q.
- **Inductive fitting.** The case where the threshold exists *before* the batch is seen is fitting on the previous experience (`prev22.py`).
  - On the anomaly-free experiences E3-E4, realised false alerts were 3.5-8.6 against a nominal 9.3, with a range of 0-18 per experience. That is conservative and noisy.
  - In E5-E10 it found 34-46 % recall at 0.6-2.6 false alerts.
  - The reason is that **the score scale changes with each model version** (predict-then-learn). Scores of version θ_{e-1} on E_{e-1} are not exchangeable with scores of θ_e on E_e.

**Assumptions that can fail.**
- (i) The normal score tail must lie in a GPD domain of attraction. Fisher scores built from rank p-values are bounded, so ξ̂ < 0 is possible; Fisher had ξ̂ ≈ 0.01-0.13, which is fine.
- (ii) The tail fit must not be contaminated. 20 anomalies among about 450 exceedances is acceptable. If a burst of fraud makes up > 10 % of the exceedances, the threshold rises (masking). Fix: fit on exceedances between the 95 % and 99.5 % quantiles (a truncated GPD), or use the robust POT of DSPOT.
- (iii) With an inductive fit across model versions, exchangeability breaks (shown above). Refit after every update on the 500 canary-good records (`governance.py`) or on the records of the new batch.

**Cost and implementation.**
- **Cost:** one `scipy.stats.genpareto.fit` per experience, under 50 ms.
- **Implementation (about 30 lines):**
  - `feedback.py`: add `FeedbackConfig.threshold: "budget" | "spot"` and `risk_q: float = 2e-3`.
  - `alert_indices()` → `spot_alerts(scores, q, u_q=0.95)`, using the same code as `evt22.py::spot_thr`.
  - Log `xi`, `sigma`, `z_q` and the per-alert tail p-values in the audit log (`governance.py`).
  - Report "AV / recall / FDP at q" as secondary metrics. This is **not** a change to the primary AUPRC, and it must be declared before any new confirmatory test.

## Rank 2: Anytime-valid calibration and drift monitor with test supermartingales (e-processes), replacing MMD+ADWIN as the *monitor*

**Math.**

(a) **Calibration monitor** (pairs with Rank 1).
- Let X_i = 1[s_i > z_q] for normal records, using confirmed-normal verdicts or the canary-good set.
- H0: E[X_i] ≤ q. Betting wealth: `K_t = Π_{i≤t} (1 + λ_i (X_i - q))`, with predictable λ_i ∈ [0, 1/(1-q)) (Waudby-Smith & Ramdas 2024; e.g. aGRAPA or ONS).
- Under H0, K_t is a nonnegative supermartingale. By Ville's inequality, `P(∃t: K_t ≥ 1/α) ≤ α`.
- When it fires, refit the GPD or roll back. The guarantee holds over the whole stream however often the monitor is checked; ADWIN's δ and the per-experience MMD α do not compose this way.

(b) **Drift monitor (Vovk 2021, conformal martingales).**
- Turn each new record's nonconformity into a smoothed conformal p-value p_t against all earlier records.
- Power martingale: `M_t = Π_t ε p_t^(ε-1)`. Mixing over ε ∈ (0,1) gives the simple-mixture martingale. Conformal CUSUM / Shiryaev-Roberts variants restart it after each alarm.
- Under exchangeability the p_t are i.i.d. U(0,1), and Ville's inequality bounds the false-alarm probability.
- Nonconformity: the count surprisal `-log((c(dept, vendor)+1)/(n+1))`, or the model score.

**What it fixes here.**
- Report 04 found that the MMD+ADWIN gate fires on department-mix drift, which is present by construction, and that removing it changed nothing.
- A test martingale gives one interpretable number (the evidence against "nothing changed") with a guarantee under continuous monitoring.
- Monitor (a) answers the question that matters operationally: "is my alert threshold still calibrated?". It is a more useful target than raw input drift.

**Assumptions that fail.**
- Exchangeability is false here *by design*: the department mix drifts every experience. Monitor (b) will therefore fire almost always, so use it as a monitor or report, not as a training gate.
- Monitor (a) only needs the null rate q, which is more robust, but it needs verdicts on normal records. Using all alerted records gives labels only on alerts (selection), so use canary-good records or a small random audit sample (about 50 per experience).

**Cost:** O(n) per experience, negligible. **Implementation:** `drift.py: class BettingMonitor` and `class ConformalMartingale` (about 60 lines), logged next to the existing GateReport. **Status:** not tested numerically (would need per-record verdict streams under each model version).

**BOCPD (Adams & MacKay 2007)** is not recommended as a third detector.
- Its posterior over run length would need a likelihood model of the record stream; on per-experience summaries there are only 10 points.
- It adds prior choices (hazard rate) without a guarantee.

## Rank 3 (a negative but report-worthy result): FDR control (BH, e-BH, online LORD/SAFFRON) cannot support alerts at this signal strength

**Math.**
- **BH:** reject the k̂ smallest p-values, `k̂ = max{k: p_(k) ≤ qk/n}`. It is valid under PRDS, and conformal p-values are PRDS (Bates et al. 2023).
- **e-BH (Wang & Ramdas 2022):** `k̂ = max{k: e_[k] ≥ n/(qk)}`. It is valid under *arbitrary* dependence. Calibrator p → e = κ p^(κ-1).
- **Online FDR across experiences:** LORD (Javanmard & Montanari 2018) and SAFFRON (Ramdas et al. 2018) spend "alpha-wealth" over a stream of tests.

**EXPLORATORY.** BH on the POT tail p-values (fitted on the same batch):

| Setting | Alerts per experience, E5-E10 | Recall |
|---|---|---|
| q = 0.10 | 0.0 | ≤ 0.002 |
| q = 0.20 | 0.0-0.1 | ≤ 0.006 |
| q = 0.50 | 1.1-6.3 | 0.05-0.30 |

- An inductive conformal BH, calibrated on the previous experience's scores at q = 0.1, gave 0.0-0.7 alerts.
- **Why:** BH at q = 0.1 with n ≈ 9000 and 20 true anomalies needs p ≤ 2.2e-4 for the 20th rejection. Only 2-3 % of anomalies reach a tail p below 1e-4 (section 0).
- e-BH is never more powerful than BH with the same p-values. LORD and SAFFRON spend wealth over more tests and are more conservative still.

**Consequence for the project.**
- Do **not** claim FDR control for the alert list. The scores rank fraud well but give no individual "proof".
- The honest error statement is a PFER/risk rate: SPOT gives "n·q expected false alerts per experience" (Rank 1). The alternative is a budget, with the realised precision reported.
- This is a solid paragraph for the Discussion: it explains why ranking metrics (AUPRC, AV@80 %) are the right primary metrics.

**Batch-level alternative (untested): Higher Criticism (Donoho & Jin 2004).**
- `HC = max_{1≤i≤α0 n} √n (i/n - p_(i)) / √(p_(i)(1-p_(i)))` over externally calibrated p-values.
- It is *the* optimal-rate test for "does this batch contain a sparse, weak fraction of anomalies?". That is exactly the 20-in-9000 regime, and it fits the question "did fraud start in E5?".
- It needs a null that is not refitted on the same batch: canary-good records scored by the current model.

## Rank 4 (low priority): dependence-corrected null for the fused score (Brown 1975 / Kost & McDermott 2002)

**Math.**
- Under H0 and dependence, Fisher's `T = -2Σ log p_k` is approximated by c·χ²_f.
- `E[T] = 2K` and `Var[T] = 4K + 2Σ_{k<l} cov(-2 log p_k, -2 log p_l)`. Kost & McDermott give a polynomial in the probit correlation ρ_kl.
- Then `f = 2E[T]²/Var[T]` and `c = Var[T]/(2E[T])`.
- Here ρ is estimated label-free on the bulk of the batch (Spearman 0.55-0.68 between P and F on normals, report 16).

**Effect:**
- The ranking is unchanged for K = 2 with a single ρ, so AUPRC is unchanged. It only gives a calibrated *absolute* fused p-value.
- SPOT fitted directly on the Fisher score is already calibrated (realised 9.1-9.6 false alerts vs nominal 9.3-9.4 in E2-E4), so Brown is needed only if the fused p-value itself is shown to analysts.
- **Implementation:** 15 lines in `fusion.py` (`brown_pvalue(T, rho)`).

---

## Tested and not recommended (EXPLORATORY evidence against)

- **Empirical-Bayes (James-Stein-type) per-department score normalisation.** `s' = (s - m̃_d)/s̃_d` with `m̃_d = w_d m_d + (1-w_d) m`, `w_d = n_d/(n_d+κ)`, and the same for the MAD.
  - AP (E5-E10) always **drops**:

    | Detector, city | Raw | κ = 10 | κ = 50 | κ = 500 |
    |---|---|---|---|---|
    | Fisher, Chicago | 0.808 | 0.360 | 0.428 | 0.673 |
    | Fisher, Philadelphia | 0.830 | 0.774 | 0.782 | 0.815 |
    | P, Chicago | 0.689 | 0.403 | 0.483 | 0.651 |
    | F, Chicago | 0.728 | 0.504 | 0.556 | 0.681 |

  - **Reason:** the injected anomalies are rare *relative to the whole stream*. Normalising inside a department hides between-department rarity, and local anomalies mix departments.
  - Shrinkage only limits the damage as κ → ∞, which means no normalisation. A per-vendor version would be worse: small n_v and new vendors.
- **Neyman-Pearson / likelihood-ratio combination learned from analyst feedback.**
  - The optimal combiner is the LR f1(z)/f0(z) on z = (Φ⁻¹(1-p_P), Φ⁻¹(1-p_F)). It was fitted by logistic regression on the verdicts of the top 1 % alerts of earlier experiences, the labels the system already collects.
  - E6-E10: AP 0.848 vs Fisher 0.848 (Philadelphia) and 0.815 vs 0.820 (Chicago). The learned weight on P was 0.60-0.61.
  - Equal weighting is already close to the NP-optimal direction. The feedback labels are selected (alerts only), so the gain is nil.
- **Copula anomaly score on the features** (Gaussian copula / COPOD).
  - COPOD was already listed in report 05, and it is numeric-only. The data have one numeric field (amount) and six categorical fields.
  - A copula on categorical data is not identified without a continuous extension (jittering), and the pairwise OE counts (report 18) already cover the dependence. Not pursued.

## Suggested ordering

1. **Report, no new runs:** Rank 3 (why FDR is impossible here) and the Rank 1 table as an exploratory secondary analysis of operational alert volume.
2. **Implement and pre-register, if a later test is planned:** `threshold: spot` with q ∈ {2e-3, 5e-3} fixed in advance. The GPD is refitted per experience on the batch itself (transductive, which works) and, as a variant, on canary-good records under the current model (inductive).
   - Metrics: realised false alerts on E2-E4 vs n·q (calibration), recall / FDP / alerts on E5-E10.
3. **Optional:** the BettingMonitor on canary-good exceedances as the governance trigger.

## References (checked by web search, 2026-12-06)

- A. Siffer, P.-A. Fouque, A. Termier, C. Largouët. "Anomaly Detection in Streams with Extreme Value Theory." KDD 2017, pp. 1067-1075. doi:10.1145/3097983.3098144. https://www.eecs.yorku.ca/course_archive/2017-18/F/6412/reading/kdd17p1067.pdf
- A. A. Balkema, L. de Haan. "Residual Life Time at Great Age." Annals of Probability 2(5):792-804, 1974. doi:10.1214/aop/1176996548
- J. Pickands III. "Statistical Inference Using Extreme Order Statistics." Annals of Statistics 3(1):119-131, 1975. doi:10.1214/aos/1176343003
- S. Bates, E. Candès, L. Lei, Y. Romano, M. Sesia. "Testing for Outliers with Conformal p-values." Annals of Statistics 51(1):149-178, 2023. doi:10.1214/22-AOS2244. https://arxiv.org/abs/2104.08279
- R. Wang, A. Ramdas. "False discovery rate control with e-values." JRSS B 84(3):822-852, 2022. doi:10.1111/rssb.12489. https://arxiv.org/abs/2009.02824
- A. Javanmard, A. Montanari. "Online rules for control of false discovery rate and false discovery exceedance." Annals of Statistics 46(2):526-554, 2018. doi:10.1214/17-AOS1559. https://arxiv.org/abs/1603.09000
- A. Ramdas, T. Zrnic, M. Wainwright, M. Jordan. "SAFFRON: an adaptive algorithm for online control of the false discovery rate." ICML 2018, PMLR 80:4286-4294. https://proceedings.mlr.press/v80/ramdas18a.html
- V. Vovk. "Testing Randomness Online." Statistical Science 36(4):595-611, 2021. doi:10.1214/20-STS817. https://arxiv.org/abs/1906.09256
- I. Waudby-Smith, A. Ramdas. "Estimating means of bounded random variables by betting." JRSS B 86(1), 2024. doi:10.1093/jrsssb/qkad009. https://arxiv.org/abs/2010.09686
- R. P. Adams, D. J. C. MacKay. "Bayesian Online Changepoint Detection." arXiv:0710.3742, 2007. https://arxiv.org/abs/0710.3742
- B. Efron. "Large-Scale Simultaneous Hypothesis Testing: The Choice of a Null Hypothesis." JASA 99(465):96-104, 2004. doi:10.1198/016214504000000089. Background for the empirical null and two-groups view; not used numerically.
- D. Donoho, J. Jin. "Higher Criticism for Detecting Sparse Heterogeneous Mixtures." Annals of Statistics 32(3):962-994, 2004. doi:10.1214/009053604000000265
- M. B. Brown. "A method for combining non-independent, one-sided tests of significance." Biometrics 31(4):987-992, 1975. doi:10.2307/2529826
- J. Kost, M. McDermott. "Combining dependent P-values." Statistics & Probability Letters 60(2):183-190, 2002. doi:10.1016/S0167-7152(02)00310-3
- Ville's inequality and the Neyman-Pearson lemma are standard textbook results. The original papers (Ville 1939; Neyman & Pearson 1933) were not web-checked.
