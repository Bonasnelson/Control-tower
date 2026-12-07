# Research report 21: label-efficient, weakly supervised and human-in-the-loop anomaly detection

Question: how can the roughly 620-700 analyst verdicts per run (top 1% of each experience) be used better than
"discount confirmed normals + add them to replay"?

All numbers below are **EXPLORATORY**. They come from seeds 10-17 of `results/clean_test/` only. Nothing in
`results/clean_test2/`, `results/test2_tuning/` or seeds 20-27 was read. Nothing was tuned, and no test was run.

## 0. Simulation used for the numbers (and its sanity check)

Script: `<scratchpad>/research/sim21/sim.py`, aggregated by `agg.py`
in the same folder. The raw output is `out/*.json` (16 city-seed files). It ran single-threaded, at about 75 s per city-seed.

- Base scores: the saved per-experience scores of `t_full_ewc` (F, system + EWC), `t_periodic` (P), and the
  exploratory Fisher fusion FPF = Fisher(F, P). `t_chowliu` (CL) is also used as an extra detector.
- Analyst loop, closed: for each experience E2..E10, the analyst reviews the top 1% of the score that the method
  **actually used**, with the true injected labels (as the repo's simulated analyst does). When E_e is scored, the method
  may only use the labels from E2..E_{e-1} (delayed labels, the same as predict-then-learn). Methods fall back to the
  base score until at least 3 positives have been labelled. In practice that happens at E6, after about 15-18 positives
  were seen in E5.
- Supervised features: the frequency features of `scoring.frequency_features` (relative frequency of each categorical
  value, fitted on the past experiences), the numerical fields, and the base score as -log rank-p (the XGBOD idea).
- Metric: mean AUPRC over E5-E10, as in `clean_test_stats.py`.
- **Sanity check:** the simulated "base" rows reproduce the reported numbers exactly: Chicago F 0.728 / P 0.689 /
  FPF 0.808, Philadelphia F 0.733 / P 0.740 / FPF 0.830.

### Results (mean over 8 seeds; "wins" = seeds that beat the base; glob/loc = AP for global / local anomalies)

| City | Base | Method | AUPRC | Δ vs base | wins | AP glob | AP loc |
|---|---|---|---|---|---|---|---|
| Chicago | F | base (system + EWC) | 0.728 | – | – | 0.306 | 0.577 |
| Chicago | F | supervised XGB on alert labels only | 0.800 | +0.071 | 8/8 | 0.758 | 0.284 |
| Chicago | F | **Fisher(base, XGB on alert labels)** | **0.856** | +0.128 | 8/8 | 0.561 | 0.436 |
| Chicago | F | Fisher(base, PU-XGB: labels + unlabelled as 0) | 0.829 | +0.101 | 8/8 | 0.506 | 0.457 |
| Chicago | F | Fisher(base, DevNet, unlabelled as normal) | 0.807 | +0.079 | 8/8 | 0.495 | 0.447 |
| Chicago | F | PU-XGB with 20% of the budget spent on ranks 1-10% | 0.830 | +0.102 | 8/8 | 0.507 | 0.459 |
| Chicago | – | Fisher(F, P, CL), label-free | 0.671 | – | – | 0.168 | 0.745 |
| Chicago | – | **learned detector weights LR on [F, P, CL]** | **0.783** | | | 0.327 | 0.628 |
| Chicago | P | base | 0.689 | – | – | 0.213 | 0.696 |
| Chicago | P | Fisher(base, XGB on alert labels) | 0.870 | +0.181 | 8/8 | 0.444 | 0.573 |
| Chicago | FPF | base | 0.808 | – | – | 0.296 | 0.698 |
| Chicago | FPF | Fisher(base, XGB on alert labels) | 0.900 | +0.093 | 8/8 | 0.532 | 0.498 |
| Philadelphia | F | base | 0.733 | – | – | 0.364 | 0.514 |
| Philadelphia | F | supervised XGB on alert labels only | 0.729 | -0.005 | 4/8 | 0.661 | 0.275 |
| Philadelphia | F | **Fisher(base, XGB on alert labels)** | **0.840** | +0.107 | 8/8 | 0.575 | 0.408 |
| Philadelphia | F | Fisher(base, PU-XGB) | 0.834 | +0.100 | 8/8 | 0.553 | 0.417 |
| Philadelphia | F | Fisher(base, DevNet) | 0.828 | +0.095 | 8/8 | 0.562 | 0.407 |
| Philadelphia | F | PU-XGB with 20% exploration | 0.837 | +0.104 | 8/8 | 0.561 | 0.414 |
| Philadelphia | – | Fisher(F, P, CL), label-free | 0.889 | – | – | 0.417 | 0.639 |
| Philadelphia | – | **learned detector weights LR on [F, P, CL]** | **0.888** | | | 0.397 | 0.662 |
| Philadelphia | P | base | 0.740 | – | – | 0.276 | 0.649 |
| Philadelphia | P | Fisher(base, XGB on alert labels) | 0.874 | +0.133 | 8/8 | 0.494 | 0.521 |
| Philadelphia | FPF | base | 0.830 | – | – | 0.360 | 0.640 |
| Philadelphia | FPF | Fisher(base, DevNet) | 0.907 | +0.077 | 8/8 | 0.557 | 0.487 |

Per-experience AUPRC with base F, Chicago (E5..E10):

| Method | E5 | E6 | E7 | E8 | E9 | E10 |
|---|---|---|---|---|---|---|
| base | 0.646 | 0.626 | 0.685 | 0.808 | 0.791 | 0.813 |
| XGB alone | 0.646 | **0.511** | 0.866 | 0.925 | 0.896 | 0.953 |
| Fisher(base, XGB) | 0.646 | 0.821 | 0.880 | 0.944 | 0.907 | 0.936 |

The pattern is the same in Philadelphia, where XGB alone drops to 0.411 at E6.

### What the numbers say, and what they do not

1. **Fusing the unsupervised score with a small supervised model trained on the alert labels gives +0.08 to +0.18
   AUPRC, 8/8 seeds in every cell.** A supervised model on its own is unstable: with about 17 positives it collapses
   at E6. The fusion (rank p-values, Fisher) is what makes it safe.
2. **Almost all of the gain is on *global* anomalies.** Their AP goes from about 0.3 to about 0.55. Global anomalies
   are injected as amounts far above the 99.9% quantile, a pattern a tree learns from about 15 examples. **AP on
   *local* anomalies falls in every supervised cell** (Chicago F 0.577 → 0.436; Philadelphia F 0.514 → 0.408). Local
   anomalies are field values copied across departments, which is the "unknown pattern" case. Read this gain as "the
   learner memorised the injection recipe". It is not evidence that it would transfer to real fraud, whose types are
   many and keep changing.
3. **Learned detector weights** are logistic regression on three features: the -log p of F, P and CL. That model has
   too little capacity to learn the recipe, and it **does not lower local AP**. In Philadelphia it matches the best
   fixed fusion (0.888 vs 0.889). In Chicago it gives 0.783, where the fixed 3-way Fisher fails (0.671) because
   Chow-Liu is bad there (0.190). So the labels learn **which detector to trust in each city**, which no fixed rule
   does. This is the most transferable result. It is still below FPF on Chicago (0.808), so it is not a winner in
   every cell.
4. **Query strategy:** spending 20% of the budget on random records from ranks 1-10% (exploration, a stand-in for
   uncertainty sampling) changed AUPRC by at most ±0.005 and did not increase the number of positives labelled. With
   20 positives per experience and a 1% budget (about 90-110 alerts), top-k already catches about 15-18 of the 20.
   Exploration has nothing to find here. In real auditing it would matter more, because of the label bias (point 5).
5. **Label bias:** every negative label is a high-scoring normal. So "XGB on alert labels" learns "fraud versus
   high-scoring normals", which is the right contrast for re-ranking the top. It says nothing about the rest of the
   records, which is another reason to fuse rather than replace. PU variants (unlabelled records treated as 0) were
   not better here (0.829 vs 0.856).

## 1. Ranked methods

### #1 Learned detector weighting from feedback (AAD/GLAD-style, the low-capacity version)

- **Idea:** keep the unsupervised detectors. Use the verdicts only to learn how to *weight* them. For an experience,
  with the per-detector rank p-values p_k(x):
  `s(x) = Σ_k w_k · (-log p_k(x))`. The weights w come from logistic regression (or an AAD-style hinge/ranking loss)
  on the labelled alerts plus a sample of unlabelled records treated as 0. AAD (Das et al. 2016) does this with the
  leaf weights of an isolation forest and a hinge loss that pushes labelled anomalies above a quantile threshold τ:
  `min_w Σ_{a∈A} ℓ(τ - w·z_a) + Σ_{n∈N} ℓ(w·z_n - τ) + λ‖w - w0‖²`. GLAD (Das et al. 2019, arXiv) learns weights that
  depend on the input. Siddiqui et al. (KDD 2018) do the same thing online, with a mirror-descent update after each label.
- **Why it fits:** the repo already produces several scores per experience (system, periodic, Chow-Liu, and the
  count scores of `fusion.py`). The open question in the project is *which* fusion to pre-register. A fixed Fisher
  fusion is best in one city and worst in the other. Weights learned from the analyst settle that per stream, with
  3-5 parameters, so overfitting is limited and the injection recipe cannot be learned.
- **Labels needed:** from about 15 positives and 100 negatives (one experience with anomalies). Exploratory: Chicago
  0.783 (fixed Fisher 0.671); Philadelphia 0.888 (fixed 0.889). Local AP is not hurt.
- **Cost:** milliseconds.
- **Plug-in:** add `learned_fusion(nlp: (n, K), labelled_nlp, labelled_y, unlabelled_nlp) -> s` to `fusion.py`. To
  `AnalystFeedback`, add `confirmed_fraud` and the stored detector scores of the reviewed alerts; `review()` already
  has the verdicts. Use a fallback to Fisher until at least 3 positives have been labelled. Option: a non-negativity
  constraint, plus shrinkage towards equal weights (the λ‖w - w0‖² prior of AAD), so early weights stay close to Fisher.
- **Risk:** weights trained on biased top-1% labels favour the detector that already produced the alerts. Positives
  in this data are few and come from one recipe. In this sim it is below FPF in Chicago.

### #2 XGBOD-style supervised re-ranker on the alert labels, fused with the unsupervised score

- **Idea:** XGBOD (Zhao & Hryniewicki 2018) adds the unsupervised scores to the feature vector of a supervised GBM.
  In this setting the training set is only the reviewed alerts, and the model output is fused with the base score
  rather than replacing it: `s(x) = -2[log p_base(x) + log p_sup(x)]`, where p are rank p-values within the experience.
- **Exploratory result:** +0.09 to +0.18 AUPRC (F: Chicago 0.728 → 0.856, Philadelphia 0.733 → 0.840; P: 0.689 → 0.870,
  0.740 → 0.874; FPF: 0.808 → 0.900, 0.830 → 0.906), 8/8 seeds in every cell. Supervised alone is unstable (E6 collapse).
- **Labels needed:** works from E6 (about 17 positives and about 80 negatives).
- **Cost:** under 1 s per experience (100 trees, depth 3, under 1k rows).
- **Plug-in:** add `rerank="supervised"` to `FeedbackConfig`. `rerank()` trains on all past verdicts (store rows and
  verdicts) and returns Fisher(base, p_sup). Use the same fusion helpers in `fusion.py`.
- **Risk (large):** the gain is on global anomalies (the amount recipe), and local AP drops by about 0.1. This mostly
  measures how fast a tree learns the injection generator from the simulated analyst. The report must label it as
  such, or report AP by anomaly type next to it. For real auditing, use monotone constraints, few features, or the
  #1 low-capacity form.

### #3 DevNet / Deep SAD / PReNet (deep weakly supervised scoring with a few labelled anomalies)

- **DevNet** (Pang, Shen & van den Hengel, KDD 2019): a scoring network φ with a Gaussian reference prior,
  `dev(x) = (φ(x) - μ_R)/σ_R` with r ~ N(0,1). The loss is `(1-y)|dev(x)| + y·max(0, a - dev(x))`, with a = 5;
  unlabelled data is treated as normal.
- **Deep SAD** (Ruff et al., ICLR 2020): a Deep SVDD loss `‖φ(x) - c‖²` on unlabelled and labelled-normal records,
  and `(‖φ(x) - c‖²)^(-1)` on labelled anomalies.
- **PReNet** (Pang et al., KDD 2023): learns a score for *pairs* of records (anomaly-anomaly, anomaly-unlabelled,
  unlabelled-unlabelled) and claims better generalisation to unseen anomaly types.
- **Exploratory (DevNet only, small MLP):** Fisher(base, DevNet) gives Chicago 0.807 and Philadelphia 0.828 (with F),
  and 0.869 / 0.907 with FPF. That is close to #2 but not better, with the same loss in local AP.
- **Why it could matter:** Deep SAD fits the existing model best, because it could be a loss term on the masked MLP's
  latent code: push confirmed frauds away from the confirmed normals. This uses fraud labels inside the continual
  model rather than as an add-on. PReNet is the one designed for unseen anomaly types, which is exactly the
  local-anomaly weakness.
- **Cost:** about 10 s per experience for DevNet on CPU. Deep SAD would add a term to `training/loop.py` and needs a
  hyper-parameter η.
- **Risk:** more parameters, about 15 positives, and the same injection-recipe caveat. Not worth it over #2 for this project.

### #4 Positive-unlabelled (PU) correction and calibration

- **Elkan & Noto (KDD 2008):** if labelled positives are a random sample of all positives, a classifier of labelled
  versus unlabelled gives `p(y=1|x) = p(s=1|x)/c`, with c = p(s=1|y=1) estimated on the labelled positives. The alert
  labels break the "selected completely at random" assumption, because labels exist only for the top 1%. So the
  constant-c correction is biased here. The project should state this limitation and not use the method naively.
- **Exploratory:** PU-XGB (unlabelled as negatives) gave 0.829 / 0.834 versus 0.856 / 0.840 for the biased-only
  version. It was no better.
- **Use:** calibrating the alert threshold, i.e. turning a score into an estimated fraud probability for the
  dashboard, is more useful than ranking. With about 90 positives per run, Platt scaling on the fused score is about
  the limit. Isotonic regression would overfit.

### #5 Delayed-labels-versus-feedback split (fraud-detection practice)

Dal Pozzolo et al. (IEEE TNNLS 2018) argue that investigator **feedback** (alerts the investigators checked, a
biased sample) and **delayed labels** (all transactions, available later) should train **separate** classifiers whose
outputs are then combined, and they report better alert precision. That is the design of #2 here (feedback model
plus unsupervised model, fused), and it is the standard argument for fusing rather than mixing. It is a framing
reference for the report rather than a new method.

## 2. The repo's XGBoost baseline: what happened and why

`stream_baselines.xgboost_scores` trains on **all** labelled records of E_1..E_{e-1}, meaning full delayed labels,
not the top-1% alerts. It uses raw integer category codes and the numerical fields. Results are in
`results/tables/main.md`, from seeds 0-4 of the Week 1-4 runs, before the clean-test leak fix (they are **not** in
`results/clean_test`):

- Philadelphia AUPRC 0.58 ± 0.02 (AV@80% 24.6%); Chicago 0.67 ± 0.01 (AV@80% 19.1%); Elliptic 0.80, the best there.
- Per experience (`per_experience.md`): E5 = 0.002 in both cities, because anomalies first enter at E5 in
  `linear_spread`, so before E5 there are no positive labels and every score is 0. From there AUPRC rises: Philadelphia
  0.536 → 0.790, Chicago 0.613 → 0.863. Mean over E6-E10 (my computation from that table) is Philadelphia 0.691 and
  Chicago 0.810. **The E5 cold start drags the E5-E10 mean down by about 0.1.**
- AV@80% is very large because the supervised model gives near-zero scores, with many ties, to anomalies unlike the
  ones it has seen (new departments, local copies). The last 20% of recall therefore requires alerting a large share
  of the records. This is the textbook failure of a purely supervised model on novel anomalies, and it is why #2
  fuses with the unsupervised score.
- The raw integer codes make tree splits on arbitrary code orderings. The frequency features used in my simulation
  ("this value is rare") generalise better and need fewer labels.
- In Elliptic, labels are real and plentiful, so supervised wins outright. That is the realistic regime for supervision.

## 3. Recommendation

1. If any label-using component is added, use **#1 (learned detector weights)** as the transferable one: few
   parameters, no loss in local AP, and it answers "which fusion?" per city from the analyst.
2. Report **#2 (XGBOD-style fusion)** only as an exploratory upper bound, with AP split by anomaly type, and state
   plainly that the gain is the supervised learner picking up the global-injection recipe from labels drawn from the
   true injection.
3. Do not invest in exploration or uncertainty query strategies or in the deep methods (#3) for this data. In the sim
   they had no effect or merely matched #2.
4. Any of these would need a fresh pre-registration and fresh seeds. All numbers above are exploratory, on seeds 10-17.

## 4. References (checked by web search on 2026-12-06)

- G. Pang, C. Shen, A. van den Hengel. *Deep Anomaly Detection with Deviation Networks.* KDD 2019, pp. 353-362,
  doi:10.1145/3292500.3330871. https://arxiv.org/abs/1911.08623
- G. Pang, C. Shen, H. Jin, A. van den Hengel. *Deep Weakly-supervised Anomaly Detection* (PReNet). KDD 2023,
  pp. 1795-1807, doi:10.1145/3580305.3599302. https://arxiv.org/abs/1910.13601 (the arXiv versions differ in the
  number of datasets; cite the KDD version).
- L. Ruff, R. A. Vandermeulen, N. Görnitz, A. Binder, E. Müller, K.-R. Müller, M. Kloft. *Deep Semi-Supervised Anomaly
  Detection* (Deep SAD). ICLR 2020. https://arxiv.org/abs/1906.02694
- S. Das, W.-K. Wong, T. Dietterich, A. Fern, A. Emmott. *Incorporating Expert Feedback into Active Anomaly Discovery.*
  ICDM 2016, pp. 853-858, doi:10.1109/ICDM.2016.0102. https://web.engr.oregonstate.edu/~afern/papers/icdm16-das.pdf
  (journal extension: *Discovering Anomalies by Incorporating Feedback from an Expert*, ACM TKDD 14, doi:10.1145/3396608).
- S. Das, M. R. Islam, N. K. Jayakodi, J. R. Doppa. *Active Anomaly Detection via Ensembles: Insights, Algorithms, and
  Interpretability* (GLAD). arXiv:1901.08930, 2019 (arXiv preprint; venue not verified). https://arxiv.org/abs/1901.08930
- M. A. Siddiqui, A. Fern, T. G. Dietterich, R. Wright, A. Theriault, D. W. Archer. *Feedback-Guided Anomaly Discovery
  via Online Optimization.* KDD 2018, pp. 2200-2209, doi:10.1145/3219819.3220083.
  https://web.engr.oregonstate.edu/~afern/papers/kdd18-siddiqui.pdf
- Y. Zhao, M. K. Hryniewicki. *XGBOD: Improving Supervised Outlier Detection with Unsupervised Representation Learning.*
  IJCNN 2018, doi:10.1109/IJCNN.2018.8489605. https://arxiv.org/abs/1912.00290
- C. Elkan, K. Noto. *Learning Classifiers from Only Positive and Unlabeled Data.* KDD 2008.
  https://members.cbio.mines-paristech.fr/~jvert/svn/bibli/local/Elkan2008Learning.pdf
- A. Dal Pozzolo, G. Boracchi, O. Caelen, C. Alippi, G. Bontempi. *Credit Card Fraud Detection: A Realistic Modeling
  and a Novel Learning Strategy.* IEEE TNNLS 29(8), 2018. https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf
  (only the abstract was checked, not the full text).
