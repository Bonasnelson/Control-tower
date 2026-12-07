# 04 — Concept drift and distribution shift (Research Agent 4)

Scope: (1) measure the drift that is really in the three streams, (2) audit the M3 drift gate against its logged
outputs, (3) survey the literature with verified citations, (4) recommend what to do with the gate and which
adaptation policy can be tested here. Read-only: the scripts are in `scratchpad/research/r04/` (`drift_meas.py`,
`ell.py`, `gate.py`, `gate2.py`). Each ran in under a minute on the cached `data/processed/*.npz` files.
All numbers below are **this project's measurements** unless a paper is named.

---

## 1. Drift actually present in the streams

### 1.1 How the city experiences are built (the key fact)
`build_experiences` (`src/controltower/data/payments.py` l.215–262), which follows the Hemati et al. reference code, does
**not** order records by time. For each department it **shuffles** the record indices and cuts them into disjoint
slices of 1,000. Experience e takes slice e of every department, scaled by U[0.9, 1] (or by the linear decay for the
target department A'). This has three consequences:
* Inside a department, every experience is an **i.i.d. sample from the same pool**, so P(x | department) never
  changes. Philadelphia is one fiscal year, and `fm` (fiscal month) is spread evenly over all experiences. In Chicago,
  `check_year` and `check_month` are spread the same way.
* The only *designed* drift is a **prior (mixture) shift**: the target department's share falls linearly
  (Philadelphia 9.3% → 0.2%, Chicago 9.5% → 0.2%).
* There is an **undesigned** drift as well. Departments with fewer than about 10k records **run out of slices**. Their
  share collapses and they then vanish (table below, seed 0). Experiences shrink from about 9.5k to about 4.4k records.

| | E1–E6 | E7 | E8 | E9 | E10 |
|---|---|---|---|---|---|
| Philadelphia: departments present (of 10) | 10 | 10 (3 at 35–65%) | 7 | 7 | 7 (2 at 20–45%) |
| Chicago: departments present (of 10) | 10 (1 at 50% in E6) | 9 (2 at ≈1–10%) | 7 | 6 | 6 |
| JS(dept mix of E_e ‖ E1), Phil / Chic | ≤0.008 / ≤0.014 | 0.025 / 0.146 | 0.191 / 0.225 | 0.204 / 0.275 | 0.259 / 0.310 |
| i.i.d. control (same sizes, random split) | ≈0.0003 | | | | |

### 1.2 Field-value novelty and marginals compared with an i.i.d. control
I compared the real split with a **random i.i.d. re-split of the same normal records into the same experience sizes**
(`drift_meas.py`). Means over E2–E10:

| Field | Phil unseen% real / iid | Phil JS(prev) real / iid | Chic unseen% real / iid | Chic JS(prev) real / iid |
|---|---|---|---|---|
| vendor_name | 2.39 / 2.40 | 0.101 / 0.097 | 1.00 / 1.00 | 0.108 / 0.100 |
| contract_number | 1.28 / 1.22 | 0.074 / 0.073 | 1.48 / 1.29 | 0.109 / 0.100 |
| sub_obj / voucher_prefix | 0.05 / 0.04 | 0.012 / 0.007 | 0.01 / 0.005 | 0.003 / 0.001 |
| department | 0 / 0 | **0.020 / 0.0004** | 0 / 0 | **0.023 / 0.0004** |
| fm / check_month, check_year | 0 / 0 | ≈0.0004 both | 0 / 0 | ≈0.001–0.003 both |

The "unseen vendor" rate starts at 6% in E2 and falls to about 1% in E10. The i.i.d. control gives the **same curve**,
so it is long-tail sampling, not drift. Only the **department marginal** differs from the control, and the other fields
change only through that mixture. Amount (min–max scaled) has a flat mean.

**City classification.** The cities have no concept drift and no real temporal drift. They have (a) an **incremental
prior shift** (the linear decay of A'), and (b) a **sudden mixture contraction** at E7–E8 ("disappearing classes"),
which is a by-product of the benchmark construction. The injected anomalies (20 in each of E5–E10) are **point
anomalies, not drift**. Each one is unique: the global anomalies have one-off vendor names and `GLOBAL_RARE_*` values,
and the local anomalies are random cross-department combinations. None of the drift is recurring.

### 1.3 Elliptic (`ell.py`; 5 time steps per experience; standardised with E1 statistics)
| E | steps | labelled % | illicit / labelled % | rows with any \|z\|>10 vs E1 | JS(E_e ‖ E1) local / agg feats |
|---|---|---|---|---|---|
| 1 | 1–5 | 24.9 | 1.1 | 5% | 0 / 0 |
| 2 | 6–10 | 17.3 | 9.6 | 7% | 0.012 / 0.074 |
| 3 | 11–15 | 18.4 | 20.6 | 5% | 0.022 / 0.093 |
| 4 | 16–20 | 20.9 | 18.3 | 28% | 0.021 / 0.101 |
| 5 | 21–25 | 25.9 | 10.7 | **99.7%** | 0.020 / 0.100 |
| 6 | 26–30 | 22.5 | 22.8 | 99.8% | 0.026 / 0.117 |
| 7 | 31–35 | 23.4 | 15.9 | 99.9% | 0.037 / 0.145 |
| 8 | 36–40 | 27.0 | 7.0 | 99.9% | 0.038 / 0.158 |
| 9 | 41–45 | 26.6 | 5.5 | 100% | 0.037 / 0.153 |
| 10 | 46–49 | 17.8 | 4.6 | 100% | 0.042 / 0.156 |

* **Incremental covariate drift.** JS against E1 rises steadily, more in the aggregated (neighbourhood) features than
  in the local ones. JS against the previous experience stays small (≈0.002–0.016), which is the signature of slow,
  incremental drift.
* **Degenerate standardisation.** `agg_6`, `agg_7` and `agg_9` (and `agg_42` by E10) have small E1 spread (sd ≈ 0.11–0.22). From
  E5 on, nearly every row sits **at the ±10 clip bound** on them, and 27 features clip more than 1% of rows by E10. The
  E1-only standardiser turns slow drift into constant, saturated inputs. This may help explain why the
  surprisal/recon score ranks *below chance* (hypothesis, not measured).
* **Prevalence change.** The illicit share among labelled rows is non-monotone: 1% → 21% → 23% → 5%, with step-level
  values from 0.3% to 36%. The labelled share also moves (17–27%).
* **Sudden concept change at step 43** (in E9). This is verified in Weber et al. 2019: "the sudden closure of a dark
  market … (at time step 43)", after which "all methods … perform poorly". The illicit share falls from about 11% at
  steps 41–42 to 0.3–1.8% at steps 43–46.

---

## 2. Audit of the drift gate (`drift.py`, `docs/design/drift_gate.md`, `results/final/*_full_s{0..4}.csv`)

### 2.1 How often it fires (E2–E10, 5 seeds = 45 decisions per dataset)
| Dataset | stable | regime_change (all confirmed) | anomaly | MMD p<0.01 | ADWIN cut | breadth median [min, max] |
|---|---|---|---|---|---|---|
| Philadelphia | 30 | 10 | 5 | 33% | **0%** | 0.080 [0.026, 0.111] |
| Chicago | 19 | 22 | 4 | 58% | **0%** | 0.113 [0.033, 0.252] |
| Elliptic | 0 | 18 | 27 | **100%** | 89% | 0.048 [0.018, 0.073] |

When the gate excludes records (cities: only in `anomaly` decisions):
| Dataset | records excluded (5 seeds) | injected/illicit among them | precision | recall of injected/illicit | base rate |
|---|---|---|---|---|---|
| Philadelphia | 1,090 | 100 | 9.2% | 100/600 = 17% | ≈0.3% |
| Chicago | 1,109 | 79 | 7.1% | 79/600 = 13% | ≈0.3% |
| Elliptic | 17,116 | 63 illicit | **0.37%** | 63/22,305 = 0.3% | ≈2.6% |

### 2.2 Findings
1. **The MMD test detects the department contraction, not anomalies.** In Philadelphia it is never significant in
   E2–E6. The median p falls to the floor of 1/201 = 0.005 from E8, which is exactly when 3 departments vanish. Chicago
   reaches the floor from E6, when its 10th department halves and then disappears. In that sense the gate is *correct*:
   it finds the one real shift in the cities. On Elliptic it fires on every experience: n = 1,000 per side, and the
   covariates really do drift.
2. **Breadth is biased upwards because τ is calibrated in-sample.** τ is the 99th percentile of surprisal on the
   **replay buffer**, which the model has just trained on. New records are out-of-sample, so under *no shift* the
   breadth is about 8–11%, not the 1% the design note expects ("A stable stream gives about 0.01"). The proof is in the
   `stable` rows: Phil E2 breadth 0.084 and Chic E2 0.095 with p = 0.47 and p = 0.93. As a result, β = 0.05 is almost
   always exceeded in the cities, and a shift is labelled `regime_change`.
3. **Confirming a regime change never excludes anything.** The simulated analyst confirms when known fraud is under
   50% of the records above τ. With 20 injected anomalies among about 500–900 records above τ, it always confirms
   (28/28 city cases, 18/18 Elliptic). The gate then trains on everything. In the cities, exclusion happens only in the
   rare `anomaly` branch (9/90 decisions), which is triggered when breadth happens to fall below 5%.
4. **ADWIN does nothing in the cities.** It sees only about 8 reference chunks plus 18–38 new chunk means, and
   δ = 0.002 with the variance bound is conservative. It never cuts on Philadelphia or Chicago and is redundant with
   MMD on Elliptic. It also shuffles both sets, so it is a two-sample test rather than a sequential detector.
5. **The p-value floor is barely below α.** 200 permutations give p ≥ 0.005, so α = 0.01 can be reached, but only the
   extreme tail of the permutation distribution can reject.
6. **On Elliptic the gate works against the goal.** The excluded records are 6–7× *depleted* of illicit transactions
   compared with the base rate. High surprisal there means rare-but-licit activity, which agrees with the
   below-chance AUPRC. The anomaly/regime_change split is a coin flip, because breadth sits at about β (median 0.048).
7. **The decision tracks rollbacks only through a confound.** In the cities from E5 on, the canary rolls back in 26/40
   experiences where MMD was significant and in 10/20 where it was not (Philadelphia: 13/15 versus 6/15). Both the gate
   and the rollbacks depend on the department contraction in E7–E10, so this cannot be read as the gate predicting harm.
   Breadth correlates negatively with that experience's AUPRC (r = −0.54 Phil, −0.40 Chic, −0.30 Ell; n = 30/30/45, not
   independent across seeds). A broad surprisal shift means a harder experience, but the gate does not act on it.

### 2.3 Why ablation 1 (gate on/off) shows no effect (0.61 → 0.61 Phil; 0.82 → 0.79 Chic; 0.08 → 0.08 Ell)
* **It almost never acts.** Because of findings 2 and 3, about 90% of city decisions train on everything, which is
  exactly what the no-gate variant does.
* **When it acts, it changes little.** It removes 13–17% of the injected anomalies, which is about 17–20 records per
  run out of 120, plus about 200 normal records per run (of roughly 70k trained).
* **What it guards against does not exist in this benchmark.** The gate is meant to stop the model learning anomalies
  so that *later* similar anomalies stay surprising. But every injected anomaly is unique, and it is scored **before**
  it is learnt (predict-then-learn). Learning a one-off `GLOBAL ANOMALY VENDOR 0042` embedding, or one random
  cross-department combination, cannot hide the next anomaly. The contamination is also tiny (20 / ≈9,000 ≈ 0.2% per
  experience).
* **Other parts of the system cover the same risk.** The canary rollback undoes 3–4 of the 9 updates per run in any
  case. EWC and replay control forgetting. Neither depends on the gate.
* **Elliptic is too poor to show any gate effect.** The base detector ranks illicit below chance, so whatever the gate
  removes cannot move AUPRC.

---

## 3. Literature (all verified via publisher, arXiv or official proceedings pages)

| Method / work | Verified citation | Key idea and relevance here |
|---|---|---|
| CUSUM / Page–Hinkley | E. S. Page, "Continuous Inspection Schemes", *Biometrika* 41(1–2):100–115, 1954 | Cumulative-sum test on deviations from a reference mean. Page–Hinkley is the CUSUM variant used in stream libraries (scikit-multiflow and datadriftR docs cite Page 1954; Hinkley's own contribution not checked). Suits a *scalar* monitor such as mean surprisal across experiences, and is sequential, unlike our shuffled ADWIN |
| ADWIN | A. Bifet, R. Gavaldà, "Learning from Time-Changing Data with Adaptive Windowing", SDM 2007, pp. 443–448, doi:10.1137/1.9781611972771.42 | Adaptive window with false-positive bound δ. Designed for a *sequential* stream of single values. We feed it shuffled chunk means, which removes its temporal meaning |
| DDM | J. Gama, P. Medas, G. Castillo, P. Rodrigues, "Learning with Drift Detection", SBIA 2004, pp. 286–295 (verified via datadriftR reference list; full text not read) | Monitors the online **error rate**, so it needs labels. Usable only with the delayed-label (XGBoost) setting or with analyst-confirmed alerts |
| EDDM | M. Baena-García et al., "Early Drift Detection Method", 4th Int. Workshop on Knowledge Discovery from Data Streams, 2006 (verified via scikit-multiflow and datadriftR docs; full text not read) | Distance between errors, aimed at gradual drift. Needs labels, same caveat as DDM |
| KSWIN | C. Raab, M. Heusinger, F.-M. Schleif, "Reactive Soft Prototype Computing for Concept Drift Streams", *Neurocomputing* 2020, doi:10.1016/j.neucom.2019.11.111, arXiv:2007.05432 (river's KSWIN docs cite this paper) | Sliding-window two-sample KS test on one-dimensional input. Label-free and works on a score stream |
| MMD two-sample test | A. Gretton, K. Borgwardt, M. Rasch, B. Schölkopf, A. Smola, "A Kernel Two-Sample Test", *JMLR* 13:723–773, 2012 | The basis of our latent test. Quadratic cost, with linear-time variants available |
| Failing Loudly | S. Rabanser, S. Günnemann, Z. Lipton, "Failing Loudly: An Empirical Study of Methods for Detecting Dataset Shift", NeurIPS 2019, arXiv:1810.11953 | Published finding: two-sample tests on representations from a **pre-trained classifier** (dimensionality reduction) work best of those studied, and domain classifiers help characterise shifts and judge whether they are harmful. Relevant point: detecting a shift ≠ the shift is harmful, which is what we see in our cities |
| BBSD / label shift | Z. Lipton, Y.-X. Wang, A. Smola, "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018, PMLR 80:3122–3130 | Tests for prior shift through predictor outputs. Fits our cities, where the drift *is* a prior (department) shift |
| Label-free drift for classifiers | T. S. Sethi, M. Kantardzic, "On the Reliable Detection of Concept Drift from Streaming Unlabeled Data", arXiv:1704.00023 (2017; journal venue **unverified**) | MD3: tracks margin density so that it alarms only on shifts likely to hurt. Their argument is that unsupervised change detectors raise many false alarms, which is our gate on Elliptic |
| Streaming anomaly detection under drift | S. C. Tan, K. M. Ting, T. F. Liu, "Fast Anomaly Detection for Streaming Data", IJCAI 2011, pp. 1511–1515 | Half-Space Trees: a one-class streaming detector that adapts by window replacement, with no explicit drift test |
| Drift-aware ensembles | J. Z. Kolter, M. Maloof, "Dynamic Weighted Majority…", *JMLR* 8:2755–2790, 2007; H. M. Gomes et al., "Adaptive Random Forests for Evolving Data Stream Classification", *Machine Learning* 106:1469–1495, 2017 | Add, weight or replace experts on performance (DWM) or per-tree drift detectors (ARF). Both are supervised. The unsupervised analogue here would be an ensemble of experience-specific models weighted by canary recall |
| Surveys | J. Gama et al., "A Survey on Concept Drift Adaptation", *ACM CSUR* 46(4):44, 2014, doi:10.1145/2523813; J. Lu et al., "Learning under Concept Drift: A Review", *IEEE TKDE* 31(12):2346–2363, doi:10.1109/TKDE.2018.2876857 | Lu et al.'s framework is detection, understanding and adaptation. The sudden/gradual/incremental/recurring taxonomy used in §1 is standard and is attributed to these surveys; I did not check the exact section |
| Elliptic shift | M. Weber et al., "Anti-Money Laundering in Bitcoin: Experimenting with GCNs for Financial Forensics", KDD'19 workshop, arXiv:1908.02591 | Dark-market shutdown at step 43; all methods degrade afterwards, and even an RF retrained every step does not recover (published result) |

Unverified, not used as evidence: Ding & Fei 2013 "IForestASD" (only the pysad docs give the title; authors and venue
not confirmed).

---

## 4. Recommendations

### 4.1 Gate: **redesign it as a monitor, and do not claim it as a contribution in the report**
* The evidence says the gate is (a) in the cities, a working **mixture-shift detector** whose anomaly-exclusion path is
  practically disabled by the in-sample τ, and (b) on Elliptic, an always-on alarm that removes the wrong records.
  Ablation 1 is null for structural reasons (§2.3), not because of noise.
* For the report, with no new runs: state the null honestly, giving the τ calibration bias, the "always confirmed"
  path, and that the benchmark has unique point anomalies and no temporal drift (**threat to validity**, important).
  Report MMD as having caught the E7/E8 department contraction.
* Minimal redesign if any code time is left (hypothesis, not measured):
  1. Calibrate τ **out of sample**: hold out about 500 records of E_{e−1} from training, or reuse the predict-then-learn
     scores of E_{e−1} under the previous model. Then breadth ≈ 1% under no shift and β means something.
  2. Drop ADWIN, or replace it with Page–Hinkley on the per-experience mean surprisal *in experience order*.
  3. Test against a **fixed reference** (E1, or the data of the last retrain), not the moving buffer.
  4. On Elliptic, turn exclusion off (it removes 0.37% illicit against a 2.6% base rate).
* Removing it outright is also defensible. It costs about 1–10 s per experience and contributes nothing measurable.

### 4.2 Adaptation policy that can be tested here: **drift-triggered fresh retraining compared with the fixed schedule**
* Periodic retraining (a fresh model on all data after E1, E4, E7, E10) is the best non-JEL method (0.76 / 0.94). The
  measured shift in the cities is concentrated in E7–E10, which the MMD test already flags.
* **Hypothesis:** retraining from scratch only when the gate's MMD (against the last retrain set) rejects gives AUPRC
  and AV@80% comparable to periodic retraining with **fewer or equally many retrains**, i.e. less training time. In
  Philadelphia it would trigger at about E7/E8 and rarely before.
* **Cost:** reuses `retrain_window` / FRESH in `run_pipeline.py` with a trigger instead of a schedule, plus the existing
  `mmd_permutation_test`. Cities only, 3–5 seeds: about 1–1.5 h wall clock. Pre-register the metric (AUPRC,
  AV@80%, number of retrains, training minutes) before running. Seeds 0–4 are contaminated, so state that or use
  seeds 5–9.
* Control arm: the same number of retrains at random experiences, to separate "when" from "how many".
* Mark Elliptic as future work. Its drift is real (incremental covariate drift, prevalence change, a sudden concept
  change at step 43), but the unsupervised score is below chance, so no adaptation policy can be judged there until the
  detector works. Re-standardising per experience, or a rolling standardiser, would fix the ±10 saturation first.
