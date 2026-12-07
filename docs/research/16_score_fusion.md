# Research 16: combining and calibrating anomaly scores

Agent 16. Nothing in the repo was edited and no model was trained. The exploratory numbers come only from the saved per-record scores in `results/clean_test/scores/*.npz` (seeds 10-17, E5-E10).

**All numbers below are EXPLORATORY.** Seeds 10-17 have already been seen, and I chose the fusion rules after looking at these scores. Any claim needs confirmation on new seeds 20-27 with the fusion rule fixed in advance.

Scripts (scratchpad, not repo):
- `<scratchpad>/research/fuse16.py` tests all fusions × detector subsets.
- `<scratchpad>/research/fuse16b.py` covers agreement weighting, alerts at 80% recall and correlations.

Runtime is about 30 s on CPU for both cities, 8 seeds and 6 experiences.

## 0. Setting and key observation

Each detector gives one score per record. Within one experience (one batch), every score s_j is turned into a label-free upper-tail p-value against the batch's own empirical distribution:

    p_j(x) = #{x' in batch : s_j(x') >= s_j(x)} / (n + 1)

This is a transductive conformal p-value that uses the batch as its calibration set. Anomalies are 20 out of roughly 4.5k-9k records (0.2-0.4%), so contamination of the calibration set is negligible. The inductive variant (Proposal 1b) uses a separate set of recent normal-assumed records.

Two facts explain why fusion should help here:
1. **The detectors fail on different anomaly types.**
   - Philadelphia: periodic has global AP 0.547 and local AP 0.755. Chow-Liu has 0.686 / 0.681, and F has 0.658 / 0.675.
   - A rule that keeps a record high when *either* detector ranks it extreme can collect both.
2. **The noise on normal records is only partly correlated.** Exploratory Spearman correlation between periodic and F p-values:
   - Philadelphia: 0.68 on normals, 0.61 on anomalies.
   - Chicago: 0.55 on normals, 0.74 on anomalies.
   - On Chicago the two models agree more on anomalies than on normals. This is the textbook case where averaging cuts variance (false-positive noise) while keeping the signal (Aggarwal & Sathe 2015, bias-variance view of outlier ensembles).

Note: the metric is AP per experience, averaged. A monotone transform of a *single* detector (z-score, conformal p, entropy scaling of the total) therefore changes nothing on its own. Calibration matters only when it puts scores on a common scale before they are combined.

## 1. Exploratory results (mean over 8 seeds × E5-E10; AP all / AP global / AP local)

| Method | Phila AP | glob | loc | alerts@80%R | Chicago AP | glob | loc | alerts@80%R |
|---|---|---|---|---|---|---|---|---|
| periodic (alone) | 0.740 | 0.547 | 0.755 | 34 | 0.689 | 0.438 | 0.827 | 146 |
| F = full_ewc (alone) | 0.733 | 0.658 | 0.675 | 49 | 0.728 | 0.577 | 0.771 | 77 |
| Chow-Liu (alone) | 0.720 | 0.686 | 0.681 | - | 0.190 | 0.013 | 0.332 | - |
| **Fisher(periodic, F)** | **0.830** | 0.727 | 0.802 | **24** | **0.808** | 0.646 | 0.887 | **63** |
| Stouffer(periodic, F) | 0.829 | 0.725 | 0.801 | - | 0.809 | 0.648 | 0.887 | - |
| rank mean / Borda (periodic, F) | 0.817 | 0.705 | 0.792 | - | 0.803 | 0.641 | 0.884 | - |
| Cauchy (= HMP order) (periodic, F) | 0.812 | 0.704 | 0.782 | - | 0.778 | 0.603 | 0.857 | - |
| robust-z sum (periodic, F) | 0.835 | 0.724 | 0.812 | - | 0.804 | 0.642 | 0.882 | - |
| raw surprisal sum (periodic, F) | 0.834 | 0.729 | 0.807 | - | 0.801 | 0.634 | 0.884 | - |
| min-p / max-rank (periodic, F) | 0.779 | 0.659 | 0.745 | - | 0.736 | 0.545 | 0.808 | - |
| **Fisher(periodic, F, Chow-Liu)** | **0.889** | 0.855 | 0.834 | **20** | 0.671 | 0.399 | 0.800 | 128 |
| Fisher(periodic, F, EWC+replay) | 0.822 | - | - | 25 | 0.783 | - | - | 89 |
| agreement-weighted Fisher (per, F, CL) | 0.888 | - | - | 20 | 0.645 | - | - | 158 |
| agreement-weighted Fisher (all 4) | 0.875 | - | - | 21 | 0.666 | - | - | 184 |

Seed sd of AP (mean over experiences per seed): about 0.02-0.04 for every row. The Fisher(periodic, F) gain is about 0.09 AP on Philadelphia and 0.08 on Chicago over the best single detector, several seed-sds. On Philadelphia it also cuts alerts needed for 80% recall from 34 to 24 (vs the best single). On Chicago it cuts them from 77 to 63.

Main caveats:
- (a) The fusion costs two full systems (periodic retraining plus the Week-4 F system), about 2× training and scoring.
- (b) A fair control is "ensemble of two runs of the same arm with different training seeds". It cannot be built from saved scores, because the seed also changes the injected anomalies. It is needed to separate *diversity* from *plain ensembling*.
- (c) Adding Chow-Liu helps greatly on Philadelphia (0.889) but hurts on Chicago, where Chow-Liu is near random (AP 0.19). My label-free agreement weight (top-2% overlap with the consensus of the others) gave Chow-Liu 0.31 vs 0.37 for periodic on Chicago. That is not discriminative enough, so it did **not** fix this.

## 2. Ranked proposals

### Rank 1: Fisher / Stouffer combination of conformal p-values of the two neural systems (periodic + F)

**Formula.** For detectors j = 1..k with conformal p-values p_j(x):
- Fisher: T_F(x) = -2 Σ_j log p_j(x). Under independence and the null, T_F ~ χ²_{2k}. For ranking only, T_F is used as is; it gives the same order as the geometric mean of p.
- Stouffer: T_S(x) = Σ_j Φ^{-1}(1 - p_j(x)) / √k.
- Conformal p (inductive version, Proposal 1b): p_j(x) = (1 + #{c in C : s_j(c) >= s_j(x)}) / (|C| + 1), where C is a calibration set of normal-assumed records scored by the *same* model state.

**Why it should help here.**
- The log in Fisher rewards a record that is extreme for one detector. A record with p = 1/n in one detector gets -log p ≈ 9, while a typical record contributes about 1. This preserves "global anomaly seen only by F" and "local anomaly seen mostly by periodic", the OR behaviour.
- It also adds up moderate evidence from both detectors, the AND behaviour, which suppresses normals that only one model happens to flag.
- Arithmetic rank mean (Borda) is weaker. In the far tail ranks are compressed: a jump from rank 0.999 to 0.9999 counts for almost nothing. That matches the exploratory gap of 0.817 vs 0.830 on Philadelphia.
- min-p (pure OR) lets through every false positive of either model: 0.779.
- Cauchy and HMP are dominated by the smallest p, so they behave close to min-p: 0.812 / 0.778.
- Conformal p-values make the two surprisal scales comparable without labels. The raw surprisal sum also works here (0.834 / 0.801) only because both models output nats on the same fields. That will not hold for Chow-Liu or for detectors with other units.

**Label-free:** yes.

**Cost:** an O(n log n) rank per detector and experience, under 1 s on CPU. The real cost is running two systems.

**Risk:**
- Fisher's χ² calibration assumes independent p-values. The two detectors are correlated (ρ ≈ 0.55-0.68), so T_F is **not** a valid p-value. That does not matter for ranking or AP, but it does if an alert threshold is set at a nominal level. In that case use Vovk & Wang (2020) merging (e.g. 2 × arithmetic mean, or e × geometric mean) or the Cauchy combination, which stays approximately valid under dependence.
- Bates et al. (2023) also show that conformal p-values of different test points are positively dependent: BH (FDR) remains valid, Fisher over test points does not. Here Fisher combines p-values across detectors for *one* record, which is a different use, but the validity caveat still stands.
- 2× compute.
- A 2-model ensemble from the same family may gain partly from seed variance rather than method diversity. Run the same-arm two-seed control.

**Implementation sketch (about 60 + 80 lines):**
- New `src/controltower/fusion.py` with:
  - `conformal_p(scores, calib_scores=None)`, which uses the batch itself when `calib_scores is None`;
  - `fisher(ps)`, `stouffer(ps)`, `cauchy(ps)`, `rank_mean(ps)`.
- New `scripts/fuse_scores.py`:
  - loads `results/<run>/scores/{city}_{armA}_s{seed}.npz` and `{armB}`;
  - checks that `E{e}_idx` match (they do for all saved arms);
  - writes a new arm `t_fused_perF` in the same npz format, so the existing AP and alert-volume evaluation code runs unchanged.
- No training, so the gain can be checked on seeds 20-27 as soon as the periodic and F arms exist for those seeds.
- **Pre-register:** detector set {t_periodic, t_full_ewc}, Fisher, batch-transductive p.

### Rank 1b: inductive (split) conformal calibration on recent normal-assumed data

**Formula.** As in Rank 1, but C = a random 2-5k-record sample of the *previous* experience (or of the training replay buffer), scored by the current model before the batch arrives (Laxhammar & Falkman 2015 ICAD; Bates et al. 2023).

**Why.**
- It gives each record's p-value at arrival time, which suits a streaming system: no need to wait for the whole batch.
- Under exchangeability with the test normals, it gives a valid marginal false-alarm rate: P(p ≤ α) ≤ α for normals. That makes alert budgets interpretable ("alert if fused p < 0.005").

**Label-free:** yes, provided the calibration data are assumed normal. Contamination at 0.2-0.4% only makes the test slightly conservative.

**Cost:** one extra forward pass over |C| records per experience and detector, a few seconds on CPU.

**Risk:**
- Drift between E_{e-1} and E_e breaks exchangeability, so the realized false-positive rate shifts. Ranking and AP are hardly affected.
- The calibration scores must come from the same model state as the test scores. The saved npz files don't hold these, so this needs a small hook in the scoring step of `scripts/run_pipeline.py`: score a calibration index set and save `E{e}_cal_score`, about 15 lines.

### Rank 2: per-field conformal p-values inside the masked model, combined with Fisher (vs sum, vs max)

**Formula.** The masked model gives per-field surprisal u_f(x) = -log p_θ(x_f | x_{-f}) for f = 1..F (`score_records(..., per_field=True)`, `field_surprisal(per_field=True)` in `src/controltower/scoring.py`). Options:
- Current: S_sum(x) = Σ_f u_f(x).
- Entropy-normalised: S_H(x) = Σ_f u_f(x) / Ĥ_f, where Ĥ_f = mean of u_f over calibration normals (cross-entropy per field).
- Standardised: S_z(x) = Σ_f (u_f(x) - median_f) / MAD_f.
- Per-field conformal: p_f(x) = rank of u_f(x) among calibration u_f, then S_Fisher(x) = -2 Σ_f log p_f(x).
- Max: S_max(x) = max_f -log p_f(x), which equals min-p (Bonferroni-like).

**Why it should help.**
- With the raw sum, high-cardinality fields (vendor, description) dominate. Their typical surprisal is several nats, and their variance on normals swamps the 1-2-field signal of a *local* anomaly, an unusual combination where usually only one field's conditional is surprising.
- Per-field calibration gives every field the same null scale. A local anomaly with one field at p_f ≈ 1/n then stands out against F - 1 fields near uniform. This is the per-field version of the "OR plus AND" argument in Rank 1.
- It also gives reason codes on a calibrated scale.
- Max-of-fields is the pure OR rule. By analogy with the record-level results (min-p 0.779 < Fisher 0.830 on Philadelphia), I expect Fisher ≥ max, but this was **not tested**.

**Label-free:** yes.

**Cost:** F ranks per record, negligible. It needs per-field scores. These are already computed in `score_records` but not saved; saving the (n, F) matrix or calibrating online adds about 20 lines.

**Risk:**
- **Untested.** The saved npz files hold only the summed score, so I have no exploratory number.
- Fisher assumes field independence. Field surprisals are conditionals given the other fields, so they are less dependent than raw fields but not independent.
- Numerical fields that are near-continuous give ties-free ranks, which is fine. Categorical fields with mostly identical u_f give heavy ties: use `method="max"` ranks (conservative).
- Could hurt *global* anomalies: a rare value of a low-entropy field gets down-weighted relative to the raw sum when Ĥ_f is large. Check AP global vs AP local separately.

**Implementation:** in `src/controltower/training/loop.py::score_records` or `scoring.py::field_surprisal`, add an optional `calib_idx`. Compute the per-field calibration matrix once per experience, then use `fusion.conformal_p` per column plus `fusion.fisher`. About 30 lines, plus an ablation flag in `scripts/run_pipeline.py`.

### Rank 3: log-linear pooling / product of experts with Chow-Liu, gated by a label-free reliability check

**Formula.** Log-linear opinion pool of density models: log p_pool(x) ∝ Σ_j w_j log p_j(x), with w_j ≥ 0 (Genest & Zidek 1986; product of experts, Hinton 2002). The surprisal score is then S(x) = Σ_j w_j (-log p_j(x)).
- With conformal p-values in place of densities this is weighted Fisher: S = -Σ_j w_j log p_j(x).
- Chow-Liu is an exact tree-structured density and the masked model is a pseudo-likelihood, so the raw-surprisal version is a genuine PoE up to normalisation.

**Why.**
- On Philadelphia, Chow-Liu is the best *global* detector (0.686), and adding it lifts Fisher from 0.830 to 0.889 (global AP from 0.727 to 0.855).
- On Chicago it is useless (global AP 0.013), and adding it drops Fisher from 0.808 to 0.671.
- So the weights must react to detector reliability without labels.

**Label-free options:**
- (i) Agreement weighting, w_j = overlap of the detector's top-q set with the consensus of the others (SELECT-style; Rayana & Akoglu 2016). Exploratory: did not work (Chicago 0.645).
- (ii) Held-out likelihood check: compare the Chow-Liu model's mean held-out log-likelihood or calibration of p-values on the *previous* experience with the masked model's. Set w_CL = 0 if Chow-Liu's held-out per-field surprisal is worse than the masked model's by some margin. Untested.
- (iii) Pre-register a fixed rule, e.g. "w_CL = 1 if the city's numeric-to-categorical field ratio is below X". This is weak and looks post hoc.

**Cost:** Chow-Liu is cheap on CPU (seconds), so it adds little compute compared with a second neural system.

**Risk:** high. Gating is the hard part, and an agreement-based gate failed in exploration. Without a working gate the expected effect is +0.06 on Philadelphia and -0.14 on Chicago, so it should not ship. Report it as an analysis ("detectors are complementary on Philadelphia") rather than as a method.

### Rank 4: robust within-experience standardisation (median/MAD z) + sum

**Formula.** z_j(x) = (s_j(x) - median_batch(s_j)) / (1.4826 · MAD_batch(s_j)), then S = Σ_j z_j. This is the "unifying outlier scores" idea, regularise then normalise (Kriegel et al. 2011).

**Why.** It is the simplest calibration. It matched Fisher on (periodic, F): 0.835 / 0.804.

**Risk:**
- It assumes roughly Gaussian bulk and tails. With heavy-tailed scores one detector can dominate.
- On Chow-Liu it made the triple worse on Philadelphia (0.860 vs Fisher 0.889) and was less harmful on Chicago (0.768 vs 0.671). So it is a less principled scale and does not replace the gate.
- Label-free, negligible cost.
- Useful as a sanity baseline next to Fisher.

### Not recommended (exploratory evidence against)

- **Min-p / max-rank (OR rule):** worse than any averaging rule (Phila 0.779, Chicago 0.736 for the periodic + F pair).
- **Cauchy combination and harmonic-mean p:** these are valid combiners under dependence (Liu & Xie 2020; Wilson 2019, with the dependence caveats raised by Goeman et al. 2019 and Vovk & Wang 2020). For *ranking*, however, they are tail-dominated, close to min-p. Exploratory: 0.812 / 0.778 for the pair, below Fisher. Use them only if a *valid fused p-value threshold* is needed.
- **Plain Borda / rank mean:** fine, but slightly below Fisher (0.817 vs 0.830 on Phila; 0.803 vs 0.808 on Chicago). This matches the expected compression of tail ranks.

## 3. Suggested confirmatory protocol (seeds 20-27)

1. Pre-register:
   - primary = Fisher of batch-transductive conformal p-values of {t_periodic, t_full_ewc};
   - secondaries = Stouffer and rank mean on the same pair, plus the same-arm two-seed control (needs one extra run per arm).
2. Metrics:
   - AUPRC averaged over E5-E10;
   - AP global and AP local separately;
   - alerts at 80% recall;
   - paired per-seed difference vs the best single arm, with a sign test or Wilcoxon over 8 seeds × 2 cities.
3. Report the 2× compute cost next to the gain.
4. Optional second step: per-field Fisher (Rank 2) as an ablation of the single F system. This is the only proposal that could gain *without* doubling compute.

## 4. References

Verified via web search (bibliographic details checked against publisher, dblp or arXiv records):
- Fisher, R. A. *Statistical Methods for Research Workers* (Fisher's method; classic, 1925/1932 editions). **Not checked online.** It is a standard textbook citation.
- Stouffer, S. A. et al. (1949). *The American Soldier* (Stouffer's Z). **Not checked online**; standard attribution.
- Liu, Y. & Xie, J. (2020). Cauchy combination test: a powerful test with analytic p-value calculation under arbitrary dependency structures. *JASA* 115(529):393-402. doi:10.1080/01621459.2018.1554485. https://arxiv.org/abs/1808.09011
- Wilson, D. J. (2019). The harmonic mean p-value for combining dependent tests. *PNAS* 116(4):1195-1200 (with published correction). https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6347718/
- Goeman, J. J., Rosenblatt, J. D. & Nichols, T. E. (2019). Critique of the HMP, *PNAS* (letter). Seen only as summarised in search results; **exact title unverified**.
- Vovk, V. & Wang, R. (2020). Combining p-values via averaging. *Biometrika* 107(4):791-808. doi:10.1093/biomet/asaa027. https://arxiv.org/abs/1212.4966
- Bates, S., Candès, E., Lei, L., Romano, Y. & Sesia, M. (2023). Testing for outliers with conformal p-values. *Annals of Statistics* 51(1):149-178. doi:10.1214/22-AOS2244. https://arxiv.org/abs/2104.08279
- Laxhammar, R. & Falkman, G. (2015). Inductive conformal anomaly detection for sequential detection of anomalous sub-trajectories. *Annals of Mathematics and Artificial Intelligence* 74(1-2):67-94. doi:10.1007/s10472-013-9381-7. Online 2013, issue 2015.
- Aggarwal, C. C. & Sathe, S. (2015). Theoretical foundations and algorithms for outlier ensembles. *SIGKDD Explorations* 17(1):24-47. https://dblp.org/rec/journals/sigkdd/AggarwalS15.html
- Kriegel, H.-P., Kröger, P., Schubert, E. & Zimek, A. (2011). Interpreting and unifying outlier scores. *SDM 2011*, 13-24. doi:10.1137/1.9781611972818.2. https://www.dbs.ifi.lmu.de/~zimek/publications/SDM2011/SDM11-outlier-preprint.pdf
- Rayana, S. & Akoglu, L. (2016). Less is more: building selective anomaly ensembles. *ACM TKDD* 10(4), art. 42. https://arxiv.org/abs/1501.01924
- Zimek, A., Campello, R. J. G. B. & Sander, J. (2014). Ensembles for unsupervised outlier detection: challenges and research questions. *SIGKDD Explorations* 15(1). Title seen in a search result (researchonline.jcu.edu.au/46774/); **volume and pages unverified**.
- Genest, C. & Zidek, J. V. (1986). Combining probability distributions: a critique and an annotated bibliography. *Statistical Science* 1(1):114-135. doi:10.1214/ss/1177013825
- Hinton, G. E. (2002). Training products of experts by minimizing contrastive divergence. *Neural Computation* 14(8):1771-1800. doi:10.1162/089976602760128018
