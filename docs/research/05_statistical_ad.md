# 05 — Statistical anomaly detection: why field surprisal works, count-based rivals, validity risks

Research Agent 5 (anomaly detection and statistical modelling). Phase 1–2, read-only. All repository files are unchanged.
Scratch scripts (outside the repo): `<scratchpad>\research\r05\count_baselines.py`
and `...\r05\stress.py`.

**Status of the numbers in this file.** Numbers marked **[pilot]** come from a short read-only pilot I ran (about 30 s per
city, no neural training). They are *exploratory*:
(a) they use seeds 0–4, which are already contaminated by repeated inspection;
(b) I tried 4 count-based variants and the best variant differs by city (selection bias);
(c) the protocol is close to the pipeline's but is not the same code path (see §3.3).
Treat them as hypotheses to confirm on fresh seeds, not as project results. All other project numbers come from
`results/tables/*.md`.

---

## 1. How the anomalies are made (`src/controltower/data/payments.py`)

- **The pool is fixed across seeds.** `run_pipeline.load_dataset` always calls `load_or_prepare(name, seed=0)`, so the
  100 global and 100 local injected records are the same for every seed. The seed changes only which 60 + 60 enter
  E5–E10 (`build_experiences`) and which of the remaining 80 become the canary "known-bad" set (`build_canary`). The brief's
  phrase "a seed changes the injected-anomaly draws" is therefore only partly true. Seed-to-seed std **underestimates**
  the variance due to the injection itself.
- **Global (group 1000).** A random real record gets three changes:
  1. `vendor_name = "GLOBAL ANOMALY VENDOR i"`, a unique value never seen before;
  2. one other non-dept categorical field gets a unique unseen value `GLOBAL_RARE_<f>_i`;
  3. every numerical field is set to U[2,5] × its 0.999 quantile.

  So each global record has two never-seen codes and an amount far outside the training range.
- **Local (group 2000).** The record keeps its department and its amount (amount is not a categorical field, so it is not
  resampled). **Every other categorical field** is copied from a random record of a *different* department, and the
  source department is drawn independently for each field. On Philadelphia this is 6 of the 7 categorical fields
  (including `fm`, the fiscal month); on Chicago it is 5 of 6. Each value is common on its own (values are sampled in
  proportion to their frequency), but every pairwise combination with the department, and most pairs among the swapped
  fields, are cross-department and therefore rarely or never seen.
- **Encoding.** The vocabulary is built over the whole table, anomalies included (`max_vocab` explicitly keeps
  anomaly-only values on Chicago). Embedding rows and output-head columns for unseen codes therefore exist but are never
  trained before the record arrives. This also holds for genuinely new vendors in normal data, so it is symmetric and not
  a leak. Min-max scaling of the amount uses the full table *including* the global anomalies' 2–5× amounts. As a result
  the scale is set by the anomalies, and normal amounts are compressed into about [0, 0.2–0.5]. This is a mild
  preprocessing leak: no labels are used, but the test data shapes the feature scale.
- **The canary known-bad set is drawn from the same generator** (unused pool records). Rollback (M5) therefore optimises
  recall on *this injection mechanism*, which is a circularity to mention in the report.

## 2. Why field surprisal works and the other scorers are weaker (mathematics)

### 2.1 Field surprisal = negative log pseudo-likelihood
For record x with fields x_1..x_F, `MaskedFeatureModel.field_scores` hides field j alone and returns
−log q_θ(x_j | x_{−j}) for categorical fields, and (x̂_j − x_j)² for the numeric field. The score is

  S(x) = Σ_j −log q_θ(x_j | x_{−j})  (+ squared error terms),

which is the negative log of Besag's (1975) **pseudo-likelihood** PL(x) = Π_j p(x_j | x_{−j}). Training with random
masking (ratio 0.3) fits these full conditionals approximately. A mask ratio of 0.3 conditions on about 70% of fields,
whereas at test time the model conditions on all but one; this train/test mismatch is small with only 7–8 fields.
Pseudo-likelihood is the natural score here because:

1. **It sees interactions.** For a local anomaly every swapped field j has small p(x_j | dept, other fields), because the
   value is inconsistent with the context. The record therefore gets about k large terms, where k = 5–6 is the number of
   swapped fields. Marginal-frequency scores (AVF, IF on frequency features) cannot see this at all.
2. **Sum aggregation rewards multi-field corruption.** S grows roughly linearly in the number of inconsistent fields. A
   normal record with one rare field (for example a new vendor) gets one large term; a local anomaly gets 5–6. *The
   injection corrupts the maximum possible number of fields, which is exactly the regime where summed pseudo-likelihood is
   strongest.* See §3.4: detectability falls steeply as k decreases.
3. **Unseen codes get very high surprisal.** An output column that was never a target only receives the softmax gradient
   −p_k, so its logit is pushed down at every step and −log q for an unseen value is large. The untrained (random-init,
   N(0,1)) input embedding of an unseen value also perturbs the predictions of the *other* fields. A global record has two
   such values, which is why surprisal also catches globals.
4. **The numeric term is weakly scaled.** A squared error on [0,1] scale is a Gaussian NLL with fixed σ² = 1/2 and no
   normaliser. It is on a different scale from categorical nats and contributes little; a global's amount gives about
   0.1–1 versus several nats for an unseen code. Globals are caught mainly through their categorical fields. On Elliptic
   (165 numeric features, no categoricals) the score is a sum of unit-variance squared errors, a badly calibrated Gaussian
   PL. In addition, illicit transactions there are not "rare combinations" (about 10% of labelled rows). Both points help
   explain why Elliptic AUPRC (0.08) is below chance (0.128).

### 2.2 Why reconstruction error is weaker (0.38 / 0.62)
`recon_error` uses an all-False mask: every field is visible, and the error measures copying through the bottleneck.
For a local anomaly every value is common and has a well-trained embedding, so the network copies each one with low
cross-entropy whatever the combination. This is the familiar "autoencoders generalise so well that they also
reconstruct anomalies" failure (Gong et al., ICCV 2019). Copying fails only for untrained codes, so recon error detects
globals and largely misses locals. Formally, recon error estimates −log q(x_j | x_j, x_{−j}), which conditions on the
answer; it is not a likelihood at all.

### 2.3 Why latent kNN fails (0.07 / 0.07)
The encoder's latent z is trained only to support masked prediction, not to preserve density, so Euclidean distance in z
is not a density proxy. A local anomaly is a mix of common per-field tokens, and the encoder (an MLP over concatenated
embeddings) maps it to a point between the clusters of its source departments. Such points are not necessarily far from
normal codes. Meanwhile many normal records with new or rare vendors land in sparse regions. kNN distance also measures
how *diverse* a region is, not only how *improbable* it is. The result is close to chance (about 0.003 prevalence, and
AUPRC is 0.07).

### 2.4 Why fused (mean percentile rank) is weaker than surprisal alone (0.46 / 0.51)
The fused score is r̄ = (r_recon + r_surp + r_knn)/3, where each r ∈ [0,1] is the rank against a calibration half of at
most 10,000 records.

1. **Saturation.** Every record above the calibration maximum gets r = 1. All anomalies *and* the top ~0.01% of normals
   tie on r_surp = 1, and the magnitude information of surprisal (how far above) is lost.
2. **Tail dilution.** At prevalence about 0.002 the ordering that matters is inside the top 0.5%. A near-random component
   (r_knn has AUPRC 0.07) adds roughly U(0,1)/3 noise, with standard deviation about 0.096. That is much larger than the
   tail gaps of r_surp, which are around 10⁻³. The ordering in the top tail is therefore set by the weakest components.

Rank-averaging is a known weak combiner for rare-event detection. Tail-aware combiners keep extremes, for example
Σ −log(1 − r + 1/n) (Fisher-style) or max-rank. This is a cheap fix, but it is unmeasured.

## 3. Pilot: count-based detectors on the same benchmark **[pilot]**

### 3.1 Methods (all exact counts, Dirichlet/additive smoothing α = 0.5; amount → 20 quantile bins fitted on train plus an overflow bin for values above the training maximum)
- **indep (AVF-like)**: −Σ_j log p̂(x_j). This is the log form of AVF (Koufakou et al. 2007) and HBOS
  (Goldstein & Dengel 2012).
- **pair_cond_mean**: Σ_j mean_{k≠j} −log p̂(x_j | x_k), where p̂(x_j | x_k) = (c_jk + α)/(c_k + αV_j). This is a
  pairwise-conditional score in the spirit of Das & Schneider (2007).
- **pair_cond_best**: Σ_j min_{k≠j} −log p̂(x_j | x_k), using the best single predictor.
- **chow_liu**: −log p_T(x), where T is the maximum-MI spanning tree (Chow & Liu 1968) learned from training counts.

Protocol: predict-then-learn on `linear_spread`. To score E_e (e = 5..10) I use counts from **all** records of E1..E_{e−1},
unlabelled and with any earlier anomalies included. This makes it "JEL-like": no decay and no gate. Metrics are AUPRC and
AV@80 per experience, averaged over E5–E10 and then over seeds 0–4. I did not remove the 500 canary normals from E1.

### 3.2 Results (mean ± std over 5 seeds) **[pilot]**
| Detector | Phil AUPRC | Phil AV@80 | Chic AUPRC | Chic AV@80 | CPU time, 5 seeds × 6 exps |
|---|---|---|---|---|---|
| indep / AVF | 0.10 ± 0.02 | 57.7% | 0.50 ± 0.01 | 35.2% | (all four together) |
| pair_cond_best | 0.12 ± 0.02 | 9.2% | 0.60 ± 0.03 | 1.8% | |
| pair_cond_mean | 0.53 ± 0.04 | 1.6% | **0.95 ± 0.02** | **0.29%** | |
| **chow_liu** | **0.72 ± 0.03** | **1.05%** | 0.63 ± 0.03 | 0.56% | 19 s Phil / 11 s Chic |
| *project, for reference:* Ours (no EWC) | 0.62 | 1.1% | 0.79 | 0.9% | ~16 / 13 min per run |
| *project:* JEL / periodic | 0.78 / 0.76 | 0.4% | 0.94 / 0.94 | 0.3% | 73 / 30 min |
| *project:* Isolation Forest (freq. features) | 0.21 | 17.6% | 0.20 | 19.6% | |

Split by kind (AUPRC computed on that kind plus the normals):

| Detector | Phil global | Phil local | Chic global | Chic local |
|---|---|---|---|---|
| AVF | 0.19 | 0.00 | 0.93 | 0.03 |
| chow_liu | 0.59 | 0.77 | 0.48 | 0.56 |
| pair_cond_mean | 0.53 | 0.34 | 0.96 | 0.91 |

Readings:
- **Marginal frequency is blind to locals** (AUPRC about 0.002–0.03, which is chance). This explains why the project's
  Isolation Forest, whose features are exactly marginal frequencies, is weak. It is not evidence that "classical methods
  are weak".
- **AVF is weak on Philadelphia globals (0.19).** Philadelphia normal data contain many genuinely new vendors and
  contract numbers in every experience, so "has unseen values" is not specific. The benchmark is therefore not trivially
  solved by a novelty rule on Philadelphia. On Chicago the `max_vocab = 2000` cap maps rare normal values to `__OTHER__`
  (which is common), so unseen values *are* nearly unique to globals and AVF reaches 0.93 on globals. **This is a
  Chicago preprocessing artefact that makes globals easy.**
- **Second-order count models reach the neural model's level.** On the pilot numbers, a tree or pairwise count model
  matches or exceeds "Ours" and comes close to JEL/periodic, at roughly 1/1000 of the compute. The 4-variant selection
  (Chow–Liu best on Philadelphia, pairwise mean best on Chicago) is a caveat. A single pre-declared choice, Chow–Liu, gives
  0.72 / 0.63: above Ours on Philadelphia and below it on Chicago.

### 3.3 Comparability caveats
- The count models use all past data with no forgetting (like JEL). Ours uses a 2,000-record buffer plus fine-tuning.
- I did not use canary removal, the gate, or feedback.
- The neural numbers come from the pipeline's code path (`metrics.py`). Mine use the same `average_precision_score` and
  the same AV@80 definition (share of the experience alerted to reach 80% recall), but are computed independently.
- Fresh seeds (≥5) and a single pre-registered variant are needed before any claim.

### 3.4 Stress test: does the advantage depend on "all fields swapped"? **[pilot]**
I injected 20 new in-memory anomalies per experience. Each takes a normal record of E_e and swaps only **k** random
non-dept categorical fields with values from records of other departments. These are scored against the normals of E_e
(seeds 0–2, E5–E10). AUPRC (chance ≈ 0.002):

| Detector | Phil k=1 | k=2 | k=3 | Chic k=1 | k=2 | k=3 |
|---|---|---|---|---|---|---|
| chow_liu | 0.12 | 0.22 | 0.42 | 0.03 | 0.16 | 0.27 |
| pair_cond_mean | 0.01 | 0.05 | 0.14 | 0.08 | 0.29 | 0.43 |
| AVF | 0.004 | 0.003 | 0.004 | 0.005 | 0.005 | 0.004 |

The benchmark's local anomalies (k = 5–6) are the *easiest* case of a "rare combination". Detectability drops steeply
toward k = 1, which is the realistic case: a single miscoded account or vendor. **The neural surprisal model was not run
on these variants.** Doing so is the key validity test (§5).

## 4. Literature survey (verified)

Each entry was checked on the publisher or proceedings page or the arXiv listing. Only the claims stated below are relied
on.

| Method | Reference (verified) | Relevance here |
|---|---|---|
| Pseudo-likelihood | J. Besag, "Statistical Analysis of Non-Lattice Data", *The Statistician* 24(3):179–195, 1975, doi:10.2307/2987782 | The formal object behind field surprisal |
| AVF | A. Koufakou, E. Ortiz, M. Georgiopoulos, G. Anagnostopoulos, K. Reynolds, "A Scalable and Efficient Outlier Detection Strategy for Categorical Data", ICTAI 2007, vol. 2, pp. 210–217, doi:10.1109/ICTAI.2007.125 | Linear-time, one scan, marginal frequencies only. Cannot see local anomalies (pilot: chance) |
| HBOS | M. Goldstein, A. Dengel, "Histogram-based Outlier Score (HBOS)", KI-2012 Poster & Demo Track, pp. 59–63 | The authors report it is good on global outliers and poor on local ones (feature-independence assumption) |
| Conditional / pairwise probability | K. Das, J. Schneider, "Detecting Anomalous Records in Categorical Data Sets", KDD 2007, pp. 220–229 | Scores unusual *combinations* with a ratio P(a,b)/(P(a)P(b)) and AD-trees. This is the closest prior art to pair_cond and to the local-anomaly definition |
| Feature-value couplings | G. Pang, L. Cao, L. Chen, "Outlier Detection in Complex Categorical Data by Modelling the Feature Value Couplings" (CBRW), IJCAI 2016, pp. 1902–1907/8 | Intra- and inter-feature coupling scores via biased random walks; categorical-data baseline |
| Compression-based | L. Akoglu, H. Tong, J. Vreeken, C. Faloutsos, "Fast and Reliable Anomaly Detection in Categorical Data" (CompreX), CIKM 2012, pp. 415–424, doi:10.1145/2396761.2396816 | Parameter-free; the authors report linear scaling. A code length is a likelihood score |
| Chow–Liu tree | C.K. Chow, C.N. Liu, "Approximating Discrete Probability Distributions with Dependence Trees", IEEE T-IT 14(3):462–467, 1968, doi:10.1109/TIT.1968.1054142 | The KL-optimal tree is the maximum-MI spanning tree. This gives an *exact, normalised* likelihood from pair counts |
| Bayesian-network likelihood for anomalies | W.-K. Wong, A. Moore, G. Cooper, M. Wagner, "Bayesian Network Anomaly Pattern Detection for Disease Outbreaks", ICML 2003, pp. 808–815 | A BN as the baseline distribution for a stream with changing conditions (WSARE 3.0) |
| COPOD | Z. Li, Y. Zhao, N. Botta, C. Ionescu, X. Hu, "COPOD: Copula-Based Outlier Detection", ICDM 2020, pp. 1118–1123, arXiv:2009.09463 | Empirical-copula tail probabilities; parameter-free; numeric. A candidate cheap baseline for **Elliptic** |
| ECOD | Z. Li, Y. Zhao, X. Hu, N. Botta, C. Ionescu, G.H. Chen, "ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions", IEEE TKDE 35(12):12181–12193, 2023, arXiv:2201.00382 | Per-dimension ECDF tails, aggregated. Same role as COPOD, and in PyOD |
| Robust covariance (MCD) | P.J. Rousseeuw, K. Van Driessen, "A Fast Algorithm for the Minimum Covariance Determinant Estimator", Technometrics 41:212–223, 1999 | Robust Mahalanobis for numeric data (Elliptic). Contamination-robust reference statistics for the drift gate |
| Deep SVDD | L. Ruff et al., "Deep One-Class Classification", ICML 2018, PMLR 80:4393–4402 | Minimum-volume hypersphere around embeddings. Like latent kNN it scores *distance in a learned space*, so §2.3's critique applies. I do not recommend it here |
| AE over-generalisation | D. Gong et al., "Memorizing Normality to Detect Anomaly" (MemAE), ICCV 2019, pp. 1705–1714, arXiv:1904.02639 | Documents the failure of reconstruction error described in §2.2 |
| EVT thresholds | A. Siffer, P.-A. Fouque, A. Termier, C. Largouët, "Anomaly Detection in Streams with Extreme Value Theory" (SPOT/DSPOT), KDD 2017, pp. 1067–1075, doi:10.1145/3097983.3098144 | Generalised Pareto fit to the score tail gives thresholds at a target risk q; DSPOT handles drift |
| Streaming counts | G. Cormode, S. Muthukrishnan, "An Improved Data Stream Summary: The Count-Min Sketch and its Applications", J. Algorithms 55(1):58–75, 2005 | Sublinear-memory pair counts if vocabularies grow |
| Streaming count-based AD | S. Bhatia, B. Hooi, M. Yoon, K. Shin, C. Faloutsos, "MIDAS", AAAI 2020, 34(4):3242–3249 | Precedent: count-min sketches with decay and a statistical test as a constant-memory stream detector |
| Accounting AD (domain) | M. Schreyer, T. Sattarov, D. Borth, A. Dengel, B. Reimer, arXiv:1709.05254 (2017) | Domain origin of the autoencoder approach that Hemati et al. build on |

Mixture models (latent-class / multinomial mixtures, GMMs): I found no single canonical anomaly-detection paper that I
could verify in the time available, so none is cited. Conceptually, a K-component categorical mixture
p(x) = Σ_k π_k Π_j θ_kj(x_j) can model "department-conditional independence". It would catch locals, because the swapped
fields come from other departments' components. It sits between AVF (K = 1) and Chow–Liu in expressiveness.

## 5. Validity risks (test-design overfitting) — flagged, not wins

1. **Locals are maximally corrupted (k = 5–6 swapped fields), each from an independent other department.** Any detector
   that sums per-field or per-pair inconsistency (field surprisal, pair_cond_mean, Chow–Liu, Das & Schneider) is favoured
   by construction. An advantage of *any* candidate over the current model that appears only at k ≥ 5 is an exploitation
   of the generator. The k-swap stress test (§3.4) must accompany any scorer claim.
2. **A detector keyed on department (for example −log p(x_j | dept))** would exploit the fact that the department is the
   one field left untouched. Do not propose dept-anchored scores as "wins". Chow–Liu learns its tree from MI with no
   dept prior, but the dept field will likely be a hub. Report the learned tree.
3. **Globals carry two unique synthetic codes and an amount of 2–5× the 99.9th percentile.** On Chicago, the vocabulary
   cap makes "unseen value ⇒ anomaly" nearly perfect (AVF global AUPRC 0.93 [pilot]). A rule such as "number of unseen
   values + amount > training max" would score highly without learning anything. Report global and local AUPRC
   separately, and report Chicago globals with this caveat.
4. **Min-max scaling uses the anomalies' amounts.** This is mild, but test-set statistics set the scale. The overflow-bin
   approach in §3.1 avoids it.
5. **The canary known-bad set comes from the same generator.** Rollback tunes toward this generator, so canary recall is
   not independent evidence of real-fraud ability.
6. **The anomaly pool is fixed across seeds** (prepared with seed 0). Seed std excludes injection variance. A fair
   variance estimate needs `load_or_prepare(seed=s)` pools (new cached npz files), which is future work if time is short.

## 6. Two concrete candidates

### C1 — Decayed Chow–Liu count model (cheap baseline; possibly a scorer replacement)
**Model.** Discretise numeric fields into B quantile bins fitted on E1, plus an overflow bin for values above the
reference maximum. Keep decayed counts c_j(v) and c_jk(u,v) for all pairs (F = 8 gives 28 tables). Use Dirichlet
smoothing α and an explicit unseen-value mass:

  p̂(x_j = v) = (c_j(v) + α)/(N + α(V_j + 1)),  p̂(x_j = u | x_k = v) = (c_jk(u,v) + α)/(c_k(v) + α(V_j + 1)).

The tree is T = maximum spanning tree on Î(j;k) computed from the decayed counts. The score is
s(x) = −log p̂(x_r) − Σ_{(j←k)∈T} log p̂(x_j | x_k). This is an exact normalised likelihood: no pseudo-likelihood
approximation and no training.

**Streaming update after experience t.** Predict on E_t first, then:
- C ← λ·C + counts(E_t \ excluded), with λ ∈ {1, 0.8, 0.5}; λ = 1 is JEL-like and λ < 1 forgets drifted departments;
- recompute MI and the tree (O(F² log F)).
- The existing drift gate's exclusion rule can be reused: do not add records above the 99th percentile of s.
- If vocabularies explode, replace c_jk with a count-min sketch (Cormode & Muthukrishnan 2005), as in MIDAS.

**Cost.** Counting is O(n·F²) per experience, about 0.3–0.6 s for 9k records in numpy [pilot]. Memory is O(Σ_jk nnz(c_jk)).
Scoring is O(F) lookups per record. Feedback (M4) can be added as count updates on confirmed normals. The canary
"rollback" becomes "restore previous counts".

**Falsification (pre-register before running).**
- (a) On fresh seeds 5–9, λ = 1, B = 20, α = 0.5 (fixed now), a Chow–Liu AUPRC below FT+replay (0.56 / 0.74) on both
  cities means it is not a strong baseline.
- (b) On the k-swap stress test (k = 1, 2, 3), if field surprisal beats Chow–Liu at every k, the neural model's
  conditional modelling is shown to add value. If instead Chow–Liu wins only at k = 5–6, its pilot advantage is
  test-design exploitation.
- (c) If λ < 1 does not beat λ = 1 under the target-department decay, decay is unnecessary on this benchmark.

**Expected role.** A missing baseline. The report currently has no second-order classical detector. Its only classical
baseline, Isolation Forest, uses marginal frequencies only, so the claim "neural masked model ≫ classical" is
unsupported until C1 is reported. 

### C2 — Count-based pseudo-likelihood ("naive-Bayes field surprisal") with EVT thresholds
**Model.** This is the classical analogue of the neural score: the same PL objective with a different estimator. For
each field j:

  p̂(x_j = v | x_{−j}) ∝ p̂(x_j = v) · Π_{k≠j} p̂(x_k | x_j = v),

normalised over v ∈ vocab_j ∪ {unseen}. The score is S_NB(x) = Σ_j −log p̂(x_j | x_{−j}). Comparing S_NB with neural
S isolates **what the neural network contributes** beyond pairwise counts. If the two are equal, the "M1" contribution
is the PL score, not the network.

**Streaming update.** Use the same decayed count tables as C1, so the two candidates share state.

**Cost.** The normaliser is O(n·V_j·(F−1)) for field j, which is dominated by `vendor_name`. That is about
10⁸–10⁹ operations per experience with chunked numpy, so seconds to a minute on CPU. Restricting candidate values v to
those that co-occur with at least one of x's context values (sparse) cuts this by orders of magnitude.

**EVT add-on (threshold, not ranking).** Fit a generalised Pareto distribution to the top 2% of scores on the reference
data (SPOT; Siffer et al. 2017). The alert threshold is then z_q = t + (σ̂/γ̂)((q·n/N_t)^(−γ̂) − 1), set at a target risk
q, and updated per experience (DSPOT for drift). This replaces the fixed 99th-percentile "breadth" and canary-quantile
thresholds with a calibrated tail. It does **not** change AUPRC or AV@80, which are threshold-free. It affects the
operating-point alert count and the gate, and must be evaluated on those metrics.

**Falsification.**
- (a) If S_NB ≈ S_neural (|ΔAUPRC| < 0.03 on fresh seeds, and on the k-swap test), the report should say the gain comes
  from the scoring principle, not the model.
- (b) If S_NB is clearly worse at k = 1–2, that is evidence that the network's full-context conditioning matters, which
  is a real win for M1.
- (c) EVT is falsified if its realised alert rate on normal-only experiences (E1–E4) deviates from q by more than ×2.

**Not measured:** C2 has not been run.

## 7. Low-cost scoring fix (unmeasured)
Replace the rank-mean in `fused` with a tail-preserving combiner, such as Σ_i −log(1 − r_i + 1/(n+1)) or the max, or drop
latent kNN from the fusion. §2.4 predicts this recovers most of the gap to surprisal alone. It is a side note, because
surprisal alone is already the main scorer.

## 8. What I would put in the report (if time allows)
1. One row "Chow–Liu (counts), λ = 1" in the scoring ablation and the main table, **run on fresh seeds**, with a
   one-sentence caveat.
2. A per-kind (global/local) AUPRC split, and a k-swap robustness row (k = 1, 2, 3) for field surprisal and Chow–Liu.
3. A threats-to-validity paragraph covering §5 items 1, 3, 5 and 6.
