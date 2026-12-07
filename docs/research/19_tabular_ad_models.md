# Report 19: modern unsupervised and self-supervised tabular anomaly detectors (outside the proposal)

Research agent 19, 2026-12-06. I did not edit any repo file. I did not touch `results/clean_test2/`, `results/test2_tuning/` or seeds 20-27. All numbers below are EXPLORATORY: they come from seeds 10-12, which are a subset of seeds 10-17 that the project has already seen. They are not confirmatory. Script: `<scratchpad>/research/explore19b.py`. Raw output: `<scratchpad>/research/out19b.txt`.

## 0. Bottom line

1. **No unsupervised off-the-shelf detector beats the project's models on its own.** I ran ECOD, AVF/independence, Isolation Forest, kNN and a kNN masked-cell score. On AUPRC E5-E10 the best of them reaches 0.49 on Philadelphia and 0.53 on Chicago. Periodic retraining scores about 0.74 and 0.69, and system+EWC about 0.75 and 0.75.
2. **The reason is structural.** The "local" anomalies are combinations of common values, so every marginal or tail detector scores them about zero: AP local is 0.002-0.11 for ECOD, AVF, IForest and kNN. These detectors are excellent on the "global" anomalies: AP global is 0.80-0.89 for kNN, IForest and ECOD, against 0.43-0.55 for periodic. This matches ADBench: no single unsupervised family wins, and the best method depends on the anomaly type.
3. **They are useful as a third detector in the Fisher fusion.** On seeds 10-12:

| Fusion | Philadelphia | Chicago |
|---|---|---|
| F(P, sys) | 0.837 | 0.818 |
| F(P, sys, kNN5) | 0.867 | 0.864 |
| F(P, sys, IForest) | 0.871 | 0.894 |

   The gain comes almost entirely from AP global. Part of it, possibly most, reflects the injection procedure: amounts are pushed to 2-5x the 99.9% quantile and vendors get unseen values. Treat it as a secondary analysis.
4. **Do not add ECOD to the Fisher fusion.** It lowers AUPRC: F(P, sys, ECOD) is 0.670 / 0.695. ECOD gives local anomalies p-values near 1, because their values are all common, and Fisher punishes p near 1. Any specialist detector should enter through min-p, or through Fisher with p-values truncated at 0.5, not through plain Fisher.

## 1. Exploratory results (seeds 10-12, mean over E5-E10, predict-then-learn: fit on E1..E_{e-1}, score E_e)

Periodic (P) and system+EWC (sys) scores are the saved per-record scores in `results/clean_test/scores/*_t_periodic_s*.npz` and `*_t_full_ewc_s*.npz`. I checked that the experience indices match exactly.

| Detector | Phil AUPRC | AP glob | AP loc | Chi AUPRC | AP glob | AP loc |
|---|---|---|---|---|---|---|
| Periodic (P), saved | 0.739 | 0.546 | 0.752 | 0.686 | 0.427 | 0.834 |
| System+EWC (sys), saved | 0.746 | 0.672 | 0.686 | 0.749 | 0.629 | 0.780 |
| Chow-Liu (recomputed) | 0.728 | 0.687 | 0.696 | 0.179 | 0.011 | 0.316 |
| AVF / independence, sum -log p(x_j) | 0.112 | 0.215 | 0.002 | 0.044 | 0.077 | 0.004 |
| ECOD (own numpy implementation) | 0.412 | 0.816 | 0.002 | 0.366 | 0.712 | 0.009 |
| IForest (frequency features, 200 trees) | 0.208 | 0.385 | 0.008 | 0.458 | 0.886 | 0.007 |
| kNN, k=5 (field mismatches + abs. z log-amount) | 0.486 | 0.869 | 0.034 | 0.533 | 0.805 | 0.108 |
| kNN masked-cell (Mask-kNN analogue, k=20) | 0.332 | 0.265 | 0.232 | 0.359 | 0.228 | 0.371 |
| Fisher(P, sys) | 0.837 | 0.742 | 0.805 | 0.818 | 0.668 | 0.894 |
| Fisher(P, sys, ECOD) | 0.670 | 0.869 | 0.269 | 0.695 | 0.753 | 0.465 |
| **Fisher(P, sys, kNN5)** | **0.867** | 0.943 | 0.679 | **0.864** | 0.814 | 0.839 |
| **Fisher(P, sys, IForest)** | **0.871** | 0.948 | 0.679 | **0.894** | 0.871 | 0.837 |
| Fisher(P, sys, kNN masked) | 0.843 | 0.781 | 0.777 | 0.776 | 0.611 | 0.843 |
| Fisher(P, sys, kNN5, kNN masked) | 0.851 | 0.916 | 0.660 | 0.818 | 0.749 | 0.795 |

Spread over the three seeds: the standard deviation of Fisher(P, sys, IForest) is 0.022 on Philadelphia and 0.014 on Chicago. With n = 3 already-seen seeds this is a direction, not evidence.

**Diagnostics:**
- **Why Chow-Liu fails on Chicago (AP global 0.011).** Under the label-free vocabulary cap, the unseen vendor and contract of a global anomaly become `__OTHER__`, which is a frequent code in Chicago. The amount is cut into 20 equal-frequency bins, so an amount 5x the 99.9% quantile lands in the same top bin as the top 5% of normal amounts. Binning throws away exactly the extremeness that ECOD, kNN and IForest use. Any count-based model here needs an unbinned tail term. `fusion.CountScorer.tail` already provides one.
- **Every detector here loses some AP local when added to the fusion,** because the extra detector is uninformative on local anomalies. AP local drops from 0.805 to 0.679 on Philadelphia and from 0.894 to 0.837 on Chicago, but the global gain is larger. Min-p combination (`fusion.minp`) or truncated Fisher (cap p at 0.5) should keep most of the local AP. I did not test this.

## 2. Ranked methods

### Rank 1: kNN distance on one-hot fields + scaled amount (and its relative LOF)

- **Idea and math.** d(x, y) = sum_j 1[x_j != y_j] + w * |z(x) - z(y)|, where z = (log amount - mu) / sigma is fitted on the past experiences. Squared Euclidean distance on one-hot vectors equals 2 x (number of mismatches), so this is one-hot kNN in L1 form. The score is s(x) = (1/k) * sum over the k nearest reference records of d(x, y), with the references being a subsample of E1..E_{e-1}. LOF (Breunig et al. 2000) divides by the neighbours' local density.
- **Why it might help.** It is a fully non-parametric, model-free detector of "far from everything seen" records. It catches global anomalies without a vocabulary cap, binning or training. It is also the cheapest detector that adds information the masked MLP misses: AP global 0.87 / 0.81 against 0.55 / 0.43 for periodic.
- **Evidence.**
  - ADBench (57 datasets, 30 algorithms): "None of the unsupervised methods is statistically better than the others". kNN is the statistically best unsupervised detector for global and dependency anomalies, and LOF for local ones.
  - Bouman et al. (JMLR 2024; 33 algorithms, 52 datasets): kNN is the best on the "local" cluster of datasets, and Extended IForest is best overall.
  - Livernoche et al. (ICLR 2024): the non-parametric DTE ranking is equivalent to kNN, and it is very strong on ADBench.
- **Exploratory number.** Alone: 0.486 / 0.533. In Fisher(P, sys, kNN5): 0.867 / 0.864, against 0.837 / 0.818 for Fisher(P, sys).
- **CPU cost.** With 8,000 references, about 10k scored records and 6-7 fields, one experience takes a few seconds single-threaded. It is a chunked numpy `!=` comparison. There is no training. The memory is the reference sample, which works like a replay buffer.
- **How to plug in.** Add a model-free regime `knn` to `stream_baselines.MODEL_FREE`, as `knn_scores(data, fit_idx, eval_idx, k=5, n_ref=8000, seed)`, scored like `chowliu`. Pass its score as the third input of `fusion.fisher` / `fusion.minp`.
- **Risk.**
  1. Much of the gain is on global anomalies. Those were built with values never seen and amounts at 2-5x the 99.9% quantile, which is exactly what any distance or tail detector catches. Real fraud is rarely that blatant.
  2. The weight w and k were not tuned. Do not tune them on seeds 10-17 and then claim a confirmatory result.
  3. The reference subsample makes scores slightly random. Fix the seed.

### Rank 2: Isolation Forest / Extended IForest / Deep Isolation Forest as the "global" detector in the fusion

- **Idea and math.** Random axis-parallel splits isolate points. The score is s(x) = 2^(-E[h(x)] / c(n)), where h(x) is the path length in a random tree and c(n) the average path length of an unsuccessful BST search. IForest is Liu, Ting and Zhou (ICDM 2008); this reference was not web-checked in this session. Deep Isolation Forest (Xu, Pang et al., IEEE TKDE 2023) builds trees on random neural-network representations phi_m(x), so the splits become non-linear in x. Extended IForest uses random hyperplane cuts.
- **Why it might help.** The repo already implements it: `iforest_scores` on frequency features, which was not an arm of the clean test. In the fusion it gives the largest exploratory gain on Chicago, where Chow-Liu fails.
- **Evidence.** ADBench names CBLOF as the top-ranked unsupervised method, with IForest and ECOD among the strong ones. I did not verify the exact ranks; the statement "no unsupervised method statistically better" is verified. Bouman et al. 2024 find EIF significantly better than most of 33 algorithms. DIF reports gains over isolation-based and deep detectors (TKDE 2023, author-reported).
- **Exploratory number.** Alone: 0.208 / 0.458. In Fisher(P, sys, IForest): **0.871 / 0.894**, the best of all fusions I tried.
- **CPU cost.** 200 trees on at most 50k records: a few seconds per experience on one thread. DIF would add a small random MLP forward pass, still cheap, but it needs a torch dependency or own code. pyod is **not installed**. I installed nothing.
- **How to plug in.** The `iforest` regime already exists in `stream_baselines.py`. For the fusion, call `iforest_scores(data, past, idx)` and add it to `fusion.fisher` / `fusion.minp`.
- **Risk.**
  1. Same injection-matching caveat as kNN, and stronger. The frequency feature of an unseen value is 0, and the amount feature is raw. IForest isolates exactly those two artefacts of `inject_anomalies`. On Philadelphia IForest alone is weak (0.21), yet it helps the fusion. That pattern means it adds only the global, injection-shaped signal.
  2. Under the frozen protocol this is a new arm, so it must be pre-registered before any confirmatory use.

### Rank 3: Masked-cell / sample-sample models (MCM, NPT-AD, ICL) — the proposal's own family, done better

- **Idea and math.**
  - MCM (Yin et al., ICLR 2024) learns K mask generators m_k(x) in [0,1]^d and a reconstructor. Its score is (1/K) * sum_k ||x - G(x ⊙ m_k)||^2, with a diversity loss on the masks.
  - NPT-AD (Thimonier et al., ICML 2024) reconstructs masked features of x with a Non-Parametric Transformer that attends to the whole training set as well as to x's own features. Its score is (1/m) * sum over masks of the loss of x under mask k given D_train, with a cross-entropy loss for categorical fields.
  - ICL (Shenkar & Wolf, ICLR 2022) trains a contrastive loss that matches each window of features to the rest of the same row. Its score is the contrastive loss at test time.
- **Why it might help.** The project's masked MLP is essentially single-mask MCM. NPT-AD's "sample-sample dependence" is what kNN adds to the fusion. Its cheap ablation, Mask-kNN, which I implemented as `knn_masked`, is the non-parametric version of "hide a field, predict it". Field j is predicted from the k nearest neighbours on the other fields, and the score is sum_j -log((#agree_j + 1) / (k + 2)).
- **Evidence.** NPT-AD reports +2.4 F1 and +1.2 AUROC on 31 datasets over existing methods (author-reported), and it beats its own Mask-kNN baseline by about 11 F1. MCM is state of the art on ODDS/ADBench sets (author-reported).
- **Exploratory number.** Mask-kNN alone: 0.332 / 0.359. It is the only off-the-shelf detector with non-trivial AP local (0.23 / 0.37). In the fusion it adds little or hurts: 0.843 / 0.776. My crude Mask-kNN is far weaker than the trained masked MLP on local anomalies.
- **CPU cost.**
  - Mask-kNN: about 3x kNN, roughly 1-2 min per city-seed for E5-E10.
  - MCM: comparable to the current MLP times K masks.
  - NPT-AD: high. It attends over the training set, the number of masks grows combinatorially, and its authors flag memory and time cost. It is not suitable for this CPU budget.
- **How to plug in.** A multi-mask variant fits inside `src/controltower/models/masked.py`, scoring with several random masks per record. NPT-AD is out of scope.
- **Risk.** This is the most "honest" family: its local-anomaly signal is not tied to the amount or unseen values. But it is a model change that cannot enter the frozen confirmatory tests. Expected gain over the current MLP is unproven here.

### Rank 4: ECOD / COPOD (and AVF) — cheap tail detectors, but only via min-p

- **Idea and math.**
  - ECOD (Li et al., IEEE TKDE 2023, arXiv 2022): F_j is the per-dimension empirical CDF. O_left = -sum_j log F_j(x_j), O_right = -sum_j log(1 - F_j(x_j)), and O_auto picks the tail per dimension by sign(skew_j). The score is max(O_left, O_right, O_auto).
  - COPOD (Li et al., ICDM 2020) is the same with an empirical copula. In implementation it is close to identical.
  - AVF (Koufakou et al. 2007) uses the mean frequency of a row's values, i.e. an independence model.
- **Why it might help.** These are parameter-free and the cheapest of all detectors. They catch extreme amounts and rare values, and they are interpretable per field, which fits reason codes.
- **Evidence.** ECOD and COPOD each claim the best results on most of 30 benchmark sets (author-reported). In ADBench they are mid-to-strong, but not statistically better than the rest.
- **Exploratory number.** ECOD alone: 0.412 / 0.366, with AP global 0.82 / 0.71. AVF: 0.11 / 0.04. Fisher(P, sys, ECOD) is **worse** than Fisher(P, sys): 0.670 / 0.695.
- **CPU cost.** Milliseconds. It is a sort and a searchsorted per column.
- **How to plug in.** Only as a min-p input in `fusion.py`, or as a replacement for `CountScorer.tail`, which already is a one-column ECOD right tail.
- **Risk.** It is almost exactly a detector of the injection's global recipe, so its value on real data is unknown. It is harmful in Fisher.

### Rank 5: Foundation models for outlier detection (FoMo-0D, TabPFN unsupervised) — not recommended now

- **Idea.**
  - FoMo-0D (Shen, Wen & Akoglu, TMLR 2025, arXiv 2409.05672) is a Prior-data Fitted Network pretrained on synthetic outlier-detection tasks. At inference it predicts the outlier probability of each test point given the training rows as context, with no training or tuning.
  - TabPFN v2 (Hollmann et al., Nature 2025) supports density estimation. The experimental `tabpfn-extensions` package exposes `TabPFNUnsupervisedModel.outliers()`, which uses a chain-rule factorisation of p(x) into per-feature conditionals.
  - OUTFORMER (Ding, Wen, Klütterman & Akoglu, arXiv 2602.03018, 2026) extends FoMo-0D.
- **Evidence.** FoMo-0D outperforms most of 26 baselines on 57 datasets, with no significant difference from the second-best method (author-reported).
- **Why not here.** Context sizes are about 5k rows and dimension is limited, while the high-cardinality one-hot input here has thousands of dimensions. It needs a GPU or a large download and new dependencies, none of which are installed. Its prior is synthetic, so it is unclear how it handles high-cardinality categorical fields. No exploratory run.
- **Risk.** Cost, reproducibility, and a dependency inside a frozen protocol.

Also considered, not ranked:
- **Normalizing flows:** poor fit for high-cardinality categoricals; dequantisation is needed.
- **DTE:** the non-parametric version is kNN, already rank 1.
- **CBLOF / OCSVM:** ADBench's best for clustered anomalies, which do not occur here.

## 3. Recommendation

- If the project wants one more detector, the best cost/benefit option is a model-free **kNN** (or **IForest**, which already exists) as a third input to the fusion.
- Combine it with **min-p or truncated Fisher, not plain Fisher.** Plain Fisher with ECOD showed that a detector blind to one anomaly type can destroy that type's AP.
- Report it as a **secondary / exploratory** analysis, with an explicit caveat: its gain comes from global anomalies whose construction (unseen vendor, amount 2-5x the 99.9% quantile) is exactly what distance and isolation detectors catch.
- A fair test would also check that it does not lower AP local beyond a pre-set margin.
- None of this should touch the running test 2 (seeds 20-27).

## References (checked by web search on 2026-12-06 unless marked)

- Han, S., Hu, X., Huang, H., Jiang, M., Zhao, Y. (2022). ADBench: Anomaly Detection Benchmark. NeurIPS Datasets & Benchmarks. https://arxiv.org/abs/2206.09426. Quotes checked via https://ar5iv.labs.arxiv.org/html/2206.09426.
- Bouman, R., Bukhsh, Z., Heskes, T. (2024). Unsupervised anomaly detection algorithms on real-world data: how many do we need? JMLR 25(105). https://jmlr.org/papers/v25/23-0570.html
- Li, Z., Zhao, Y., Hu, X., Botta, N., Ionescu, C., Chen, G. H. (2023). ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions. IEEE TKDE 35(12). https://arxiv.org/abs/2201.00382
- Li, Z., Zhao, Y., Botta, N., Ionescu, C., Hu, X. (2020). COPOD: Copula-Based Outlier Detection. ICDM 2020. https://arxiv.org/abs/2009.09463
- Xu, H., Pang, G., Wang, Y., Wang, Y. (2023). Deep Isolation Forest for Anomaly Detection. IEEE TKDE 35(12). https://arxiv.org/abs/2206.06602
- Shenkar, T., Wolf, L. (2022). Anomaly Detection for Tabular Data with Internal Contrastive Learning. ICLR 2022. https://openreview.net/pdf/0eebf1238869655723cf28f17c7a559fe037b57a.pdf (venue verified; the URL was taken from search results and may point to a different OpenReview PDF).
- Thimonier, H., Popineau, F., Rimmel, A., Doan, B.-L. (2024). Beyond Individual Input for Deep Anomaly Detection on Tabular Data. ICML 2024, PMLR 235. https://proceedings.mlr.press/v235/thimonier24a.html
- Yin, J., Qiao, Y., Zhou, Z., Wang, X., Yang, J. (2024). MCM: Masked Cell Modeling for Anomaly Detection in Tabular Data. ICLR 2024. https://github.com/JXYin24/MCM
- Livernoche, V., Jain, V., Hezaveh, Y., Ravanbakhsh, S. (2024). On Diffusion Modeling for Anomaly Detection. ICLR 2024. https://arxiv.org/abs/2305.18593
- Shen, Y., Wen, H., Akoglu, L. (2025). FoMo-0D: A Foundation Model for Zero-shot Tabular Outlier Detection. TMLR. https://arxiv.org/abs/2409.05672
- Hollmann, N. et al. (2025). Accurate predictions on small data with a tabular foundation model. Nature 637, 319-326. https://pubmed.ncbi.nlm.nih.gov/39780007/
- PriorLabs: TabPFN anomaly detection docs. https://docs.priorlabs.ai/capabilities/anomaly-detection (experimental extension).
- Breunig, M., Kriegel, H.-P., Ng, R., Sander, J. (2000). LOF: Identifying Density-Based Local Outliers. SIGMOD 2000. https://doi.org/10.1145/335191.335388
- Koufakou, A., Ortiz, E., Georgiopoulos, M., Anagnostopoulos, G., Reynolds, K. (2007). A Scalable and Efficient Outlier Detection Strategy for Categorical Data (AVF). ICTAI 2007. Venue not checked in this session.
- Chow, C. K., Liu, C. N. (1968). Approximating discrete probability distributions with dependence trees. IEEE Trans. Inf. Theory 14(3). https://doi.org/10.1109/TIT.1968.1054142
- Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). Isolation Forest. ICDM 2008. Not web-checked in this session.
