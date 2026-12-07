# Research 24: Bayesian, optimization and learning-theory methods for Control Tower

Agent 24 (role: mathematician, Bayesian inference / optimization / learning theory).

**What was and was not touched**
- No repo file was edited and no training was run.
- Nothing from `results/clean_test2/`, `results/test2_tuning/` or seeds 20-27 was read.
- All computation was single-thread scoring of:
  - saved models of seeds 11-12 (`results/clean_test/versions/*.pt`);
  - saved scores of seeds 10-17 (`results/clean_test/scores/*.npz`).

**Scripts** (scratchpad, not repo), in `<scratchpad>/research/r24/`. Outputs are `out_*.txt` in the same folder.
- `exp24.py`, `exp24b.py`: temporal ensembles over saved versions, product vs mixture fusion, MC dropout, weight interpolation. About 4-8 min per city-seed.
- `snr24.py`: Gaussian-copula analysis of the fusion of periodic (P) and system + EWC (F). 8 seeds, about 1 min.
- `lam24.py`: compares the scale of the repo's EWC Fisher with the per-record Fisher that a Laplace posterior needs. About 1 min.

**All numbers are EXPLORATORY.** Seeds 10-17 have already been seen, and the model-scoring experiments use only 3 city-seeds: Philadelphia s11 and s12, Chicago s11. Every claim needs confirmation with the rule fixed in advance.

**Sanity check.** Re-scoring version v_{e-1} reproduces the stored npz AUPRC exactly for P and for EWC + replay (E): 0.781 / 0.667 / 0.684. For F, the raw model score matches the npz on Philadelphia s11 (0.738). It does **not** match on Chicago s11 (raw 0.601 vs npz 0.695) or Philadelphia s12 (0.666 vs 0.750). The Week-4 system's final score `s_final` therefore contains something beyond the raw surprisal, probably the feedback adjustment. All "F" numbers below are the raw model score.

---

## 0. Summary of the exploratory evidence

Each table cell is the mean AUPRC over E5-E10. The three columns are Philadelphia s11, Chicago s11 and Philadelphia s12.

| Score | Ph s11 | Ch s11 | Ph s12 | Mean | Δ vs base |
|---|---|---|---|---|---|
| P (periodic, reference) | 0.781 | 0.667 | 0.684 | 0.711 | |
| E = EWC + replay, version v_{e-1} | 0.707 | 0.544 | 0.618 | 0.623 | base |
| **E, temporal mixture of v_{e-1}, v_{e-2}, v_{e-3}** | **0.748** | **0.583** | **0.643** | **0.658** | **+0.035 (3/3)** |
| E, temporal product (summed surprisal) of the same 3 versions | 0.738 | 0.561 | 0.633 | 0.644 | +0.021 (3/3) |
| E, weight average of (v_{e-1}, v_{e-3}), one model | 0.728 | 0.551 | 0.630 | 0.636 | +0.013 (3/3) |
| E, MC dropout T = 8, mean surprisal | - | 0.549 | 0.616 | | ±0.005 |
| E, MC dropout T = 8, mixture | - | 0.542 | 0.594 | | −0.002 / −0.024 |
| E, MC epistemic gap only (Jensen gap) | - | 0.311 | 0.324 | | useless |
| F raw, v_{e-1} | 0.738 | 0.601 | 0.666 | 0.668 | base F |
| F, temporal mixture of (v_{e-1}, v_{e-2}) | 0.746 | 0.611 | 0.680 | 0.679 | +0.011 (3/3) |
| Weight interpolation P↔E, α = 0.25 | 0.607 | 0.551 | 0.506 | | breaks |
| Weight interpolation P↔E, α = 0.5 | 0.119 | 0.074 | 0.112 | | collapses (no linear mode connectivity) |
| P + F, product (sum of surprisals) | 0.830 | 0.700 | 0.726 | 0.752 | |
| P + F, per-field mixture (uniform BMA) | 0.811 | 0.675 | 0.736 | 0.741 | |
| P + F, Fisher combination of rank p-values | 0.829 | 0.704 | 0.727 | 0.753 | |
| P + E, product | 0.827 | 0.688 | 0.708 | 0.741 | |
| P + F + E, Fisher | - | 0.676 | 0.711 | | below P + F (0.704 / 0.727) |

**Gaussian-copula analysis of P + F**, all 8 seeds, stored npz scores (`snr24.py`):

| City | ρ(z_P, z_F) on normals | ρ on anomalies | SNR d_P | SNR d_F | d of equal-weight Stouffer | d of oracle-LDA weights | AP: equal / oracle |
|---|---|---|---|---|---|---|---|
| Philadelphia | 0.68 | 0.60 | 2.93 | 2.88 | 3.17 | 3.17 | 0.829 / 0.835 |
| Chicago | 0.56 | 0.78 | 2.71 | 2.73 | 3.08 | 3.09 | 0.809 / 0.812 |

**Fisher scale** (`lam24.py`, model v4 of E, seed 11). Trace of the per-record empirical Fisher divided by the trace of the repo's EWC Fisher (squared gradient of the mean loss of a 64-record batch):
- Philadelphia: **84**;
- Chicago: **90**;
- per parameter group: 36-118.

The median Fisher of a categorical head row is **5e-13** in Philadelphia. Rare classes get essentially no protection from EWC.

---

## 1. Ranked proposals

### Rank 1: Temporal predictive mixture over the saved versions ("version ensemble"; Bayesian model combination across time)

**Math.** Let θ_{e-1}, ..., θ_{e-K} be the last K accepted versions. These are free, because every version is already saved. For field j of record x, form the predictive mixture

  p̄(x_j | x_{-j}) = Σ_k w_k p_{θ_{e-k}}(x_j | x_{-j}),  s̄(x) = Σ_j −log p̄(x_j | x_{-j}).

With uniform weights this is a deep-ensemble / BMA predictive in which the "posterior samples" are the points of the continual trajectory. Wilson & Izmailov (2020) argue that ensembles approximate the Bayesian predictive better than single-mode methods.

The key identity is Jensen's inequality on each field:

  −log p̄_j = (1/K) Σ_k [−log p_k(x_j)] − G_j,
  G_j = (1/K) Σ_k [−log p_k(x_j)] + log (1/K) Σ_k p_k(x_j) ≥ 0.

G_j is the disagreement (epistemic) term. The mixture therefore equals the product-of-experts score (mean surprisal) **minus** the disagreement. A value that the versions disagree about is discounted. That is the "novel but normal" case: a new vendor, or a value one version has learned and another has not. A value that every version finds improbable keeps its full surprisal, which is the anomaly case.

**What it fixes in this project.** Report 17 showed that local AP of the continual arms is lost to about 1-2 % of normal records containing values on first or early contact. Those are exactly the records where successive versions disagree. The exploratory result matches this:
- mixture over 3 versions: +0.035 AP (3/3 city-seeds);
- product of the same 3 versions: +0.021.

So the disagreement discount adds about 0.014 on top of plain averaging. The E gap to P shrinks from 0.088 to 0.053, about 40 % closed. For F (2 versions) the gain is +0.011.

**What did NOT work, and why.**
- MC dropout (Gal & Ghahramani 2016) with the model's own dropout 0.1, T = 8, gives no gain, and its mixture slightly hurts. The dropout "posterior" is too narrow: its samples do not disagree on the novel values. The Jensen gap alone has AP 0.31-0.32, so the gap only works as a discount *inside* the mixture, not as a score.
- Diversity across time works because consecutive versions were trained on different data. This is the regime where deep ensembles (Lakshminarayanan et al. 2017) beat MC dropout.

**Weights.**
- Uniform is the default.
- The principled label-free choice is prequential: w_k ∝ exp(−η · L_k), where L_k is the **trimmed** mean surprisal of version k on the most recent experience. "Trimmed" means the top 1 % of records are dropped so that anomalies do not drive the weights.
- Do *not* use full BMA posterior weights Π_t p_k(E_t). With about 9k records per experience they collapse onto one version. That is BMA as "soft model selection", not combination (Minka 2000/2002). The fixed-share or switching weights of Herbster-Warmuth / van Erven et al. ("catching up faster by switching sooner") are the right way to track drift. I did not verify these two references in this session.

**Cost.**
- Training: zero.
- Scoring: K× the forward passes, i.e. 3 × 7-9 one-field-masked passes per record. Measured about 2-4 s per experience per version on one CPU thread, under 1 min per run.
- Memory: K state dicts (each < 1 MB).

**Expected effect.** About +0.02 to +0.04 AUPRC on the continual arms. Not enough alone to beat P (gap 0.05 remains on these seeds), but it combines with ranks 2 and 3.

**Implementation.**
- New `controltower/fusion.py: version_mixture(models, data, idx, weights=None)`. It calls `score_records(m, data, idx, per_field=True)` for each model and returns `-(logsumexp(-S, 0) - log K) .sum(1)` (weighted: `logsumexp(-S + log w)`).
- In `scripts/run_pipeline.py`, keep a deque of the last K accepted state dicts. The canary governor already writes them to `versions/`. Score with the mixture.
- About 30 lines.
- **Test first on saved versions of all 8 seeds 10-17.** That needs no training; about 15 min per city single-thread for E and F.

---

### Rank 2: Laplace-calibrated online EWC (principled λ, forgetting factor, prior precision), with label-free prequential selection

**Math (online Laplace; Kirkpatrick et al. 2017, Huszár 2018, Ritter et al. 2018).** The recursive posterior is approximated by a Gaussian:

  −log p(θ | D_{1:t}) ≈ −Σ_{i ∈ D_t} log p(x_i | θ) + ½ (θ − θ*_{t−1})ᵀ Λ_{t−1} (θ − θ*_{t−1}),
  Λ_t = γ Λ_{t−1} + N_t F_t + δ I · [t = 1].

Here:
- F_t is the **per-record** Fisher at θ*_t;
- γ ∈ (0, 1] is a forgetting factor (online EWC; Schwarz et al. 2018);
- δ is the prior precision (weight decay).

The repo already uses the correct single-penalty form that Huszár argues for: summed Fishers, latest anchor, γ = 1.

Dividing by the number of records per step N'_t (new plus replay, because the loss is a per-record mean) gives the minibatch objective:

  L̄_t(θ) + (1 / (2 N'_t)) Σ_k γ^{t−1−k} N_k F_k ⊙ (θ − θ*)².

The repo instead uses (λ/2) Σ_k F̂_k ⊙ (θ − θ*)², where F̂_k is the squared gradient of a **64-record batch mean**. At a mode the mean gradient is about 0, so F̂ ≈ F / r. Measured r = 84 (Philadelphia) and 90 (Chicago); r is about B = 64, slightly more because the random mask adds variance. Matching the two expressions gives

  **λ_Laplace ≈ r · N_k / N'_t ≈ 85 × 9,300 / 11,300 ≈ 70**

per summed experience, against the configured **λ = 1e4**. The configured penalty is therefore about **140×** stronger than the Bayesian posterior implies. That is equivalent to pretending each past experience held about 1.3 M records instead of 9.3k.

**Consequences.**
- (a) In the high-Fisher directions (encoder, frequent embeddings) the continual model is close to frozen. That is the warm-start / plasticity-loss gap that periodic retraining avoids (Ash & Adams 2020): "stale conditionals".
- (b) In the zero-Fisher directions EWC gives no protection at all. Those directions are the head rows of rare classes (median F of 5e-13) and the rows of unseen values. They are exactly where forgetting and novel-value errors happen.

The Laplace posterior fills those directions with the prior precision δ. That is L2-Init toward the anchor, proposed in report 17. The two proposals are the same posterior: Λ = Σ N F + δ I.

The Fisher here is the empirical Fisher, which Kunstner et al. (2019) warn is not curvature in general. So λ_Laplace is an order-of-magnitude anchor, not an exact value. That is why the final choice should be made by evidence (below).

**Principled, label-free selection of (λ, γ).** This uses the prequential principle (Dawid 1984). The model's anomaly score *on normals* is its negative log predictive likelihood. So the prequential log-loss

  PL(λ, γ) = Σ_{e} trimmed-mean_{x ∈ E_e} s_{θ_{e−1}(λ, γ)}(x)

is a label-free estimate of the marginal likelihood. It is the MDL / prequential code length; Immer et al. (2021) use Laplace marginal likelihoods for hyperparameters. Trimming drops the top 1 % of records, which removes the ~0.2-0.4 % anomalies. Choose the (λ, γ) that minimises PL **on E2-E4 only**, which is the development window that is already "burned".

- Suggested grid: λ ∈ {70, 700, 1e4} × γ ∈ {1, 0.7}. Each point is one full run: 6 runs × 20-40 min per city.
- The same criterion can tune p_unk and k of the [UNK] prior without labels.

**Why it could close the gap to P.** P is the exact joint MAP on E1..E_e, the Bayesian target. Continual learning approximates it recursively, and the approximation error has two parts: the precision is wrong (×140 here), and it is diagonal. Fixing the scale is free. Making it structured is the K-FAC option (Ritter et al. 2018): Kronecker factors per Linear layer of 256-128-32. That adds about 2× Fisher cost per experience, still seconds, and about 150 lines of code, so do it only if the scale fix helps.

**Risk.** A λ about 140× smaller could forget more. The earlier sanity choice of λ = 1e4 balanced the penalty against loss "under free drift", not against a posterior. The prequential criterion decides, without labels. Report honestly if 1e4 wins.

**Implementation.**
- `training/strategies.py: EWC`:
  - add `gamma` (`self.fisher = gamma * self.fisher + f`);
  - add an option `fisher_batch=1` (per-record Fisher, about 2048 backward passes, under 30 s), or a rescale by r;
  - add `prior_prec` δ (adds `δ * (θ − θ*)²` on all parameters).
- `configs/train.yaml`: `ewc_gamma`, `ewc_prior_prec`.
- `scripts/` helper: compute PL from the saved per-experience scores. The npz files already hold everything needed.

---

### Rank 3: Optimal score fusion: Neyman-Pearson view, product vs mixture rule, and why reweighting cannot add more

**Math.**
1. **Fisher's method is a likelihood-ratio test.** Model each detector's upper-tail p-value as Uniform(0,1) on normals and Beta(a, 1) on anomalies (a < 1), independent given the class. The likelihood ratio is Π_j a p_j^{a−1}, which is monotone in −Σ log p_j. Fisher's statistic is therefore the **uniformly most powerful** combiner for that whole family of alternatives. This is the "every combiner is a likelihood ratio for some alternative" view of Birnbaum (1954), developed in Heard & Rubin-Delanchy (2018).
   - With detector-specific a_j, the LR gives a weighted Fisher Σ (1 − a_j)(−log p_j).
   - The a_j can be estimated **without labels** by fitting a Uniform + Beta(a, 1) mixture to each detector's p-values (beta-uniform mixture; not verified as a citation here).
2. **Gaussian copula and SNR.** Let z_j = Φ⁻¹(1 − p_j). Assume normals follow N(0, Σ) with correlation ρ, and anomalies are shifted by μ. The optimal linear statistic is w ∝ Σ⁻¹ μ (Fisher LDA). Its SNR is d* = √(μᵀ Σ⁻¹ μ). With equal weights, d = (d_1 + d_2) / √(2(1 + ρ)); for d_1 ≈ d_2 this is d_1 · √(2 / (1 + ρ)).
   - Measured: d 2.93 → 3.17 (Philadelphia, ρ = 0.68) and 2.72 → 3.08 (Chicago, ρ = 0.56). This is the variance-reduction explanation of the fusion gain, with numbers.
   - **The oracle-optimal weights give d* = 3.17 / 3.09 and AP 0.835 / 0.812, against 0.829 / 0.809 for equal weights.** Weighting P + F has no headroom left (≤ 0.006 even with labels).
3. **Product vs mixture.**
   - Across *different* detectors, product / Fisher wins: P + F 0.752 / 0.753 vs mixture 0.741. Here disagreement is informative: P sees local anomalies and F sees global ones, and the product keeps both (the OR part through −log p) and adds evidence (the AND part).
   - Across *versions of one model*, the mixture wins (rank 1), because disagreement there is mostly epistemic noise on novel values.
   - This gives a clean rule for the report: **product (log-linear pooling) across detectors with complementary error types; linear pooling (mixture) across posterior samples of one model.**
4. **Adding a third detector helps only if it is less correlated, not just good.** By the formula, a third detector with SNR d_3 and correlation ρ_3 to the existing pair helps only if d_3 / d_pair > ρ_3 (the regression-residual condition of LDA).
   - E is highly correlated with F (the same model family), and P + F + E Fisher drops to 0.676 / 0.711 from 0.704 / 0.727.
   - Chow-Liu helped on Philadelphia in report 16 because it is a different model class.
   - The math recommends looking for **low-correlation** detectors (count-based, tree-based), not more neural variants.

**What it fixes.** It replaces "Fisher fusion worked empirically" with a derivation: Fisher's method is the LR test for the Beta alternative, and the gain size follows from ρ and d. It also stops wasted effort on weight tuning.

**Valid thresholds.** If alerts are issued at a nominal level, correlated p-values make the χ² calibration of Fisher's statistic invalid. Use the Vovk & Wang (2020) merging functions: e × geometric mean of p (exactly the Fisher order, scaled), or 2 × arithmetic mean. They are valid under arbitrary dependence.

**Cost.** Seconds. `fusion.py` already has `fisher`.

**Implementation.**
- `fusion.py`: add `weighted_fisher(scores, a)` and `fit_beta_uniform(p)`, an EM for the mixture π·Beta(a, 1) + (1 − π)·U with 2 parameters, about 25 lines.
- Add `vovk_wang_threshold`.

---

### Rank 4: Within-trajectory weight averaging and Fisher-weighted merging (one model, no extra scoring cost)

**Math.**
- Uniform: θ̄ = Σ_k w_k θ_{e−k}. This is SWA across experiences (Izmailov et al. 2018) or a model soup (Wortsman et al. 2022).
- Fisher-weighted merge (Matena & Raffel 2022): θ_merge = (Σ_k F_k ⊙ θ_k) / (Σ_k F_k + δ). This is the mode of the product of the versions' Laplace posteriors.

**Linear mode connectivity is the condition** (Frankle et al. 2020). The loss must stay low along the segment between the models.
- Exploratory check: P and E come from different initializations, and interpolating them **collapses** (AP 0.07-0.12 at α = 0.5). Do not merge the fresh and continual models in weight space, and do not use task arithmetic between them.
- Versions of the same trajectory *are* connected. Averaging v_{e−1} and v_{e−3} gives +0.013 (3/3) at zero extra scoring cost.
- The mixture (rank 1) is better: +0.035. Weight averaging cannot reproduce the disagreement discount, because it averages parameters, not predictions.

**Expected effect.** +0.01-0.02. Fisher weighting may add more on the rare-value rows: the most recent version would dominate where it has evidence, and older ones elsewhere. Untested.

**Cost.** Negligible. The Fishers are already computed by EWC.

**Implementation.** `strategies.py: fisher_merge(states, fishers, delta)`, about 15 lines. Use it as the served model after each experience, while EWC keeps training the raw trajectory, like an EMA "teacher" copy.

**Fit with optimization.** This is the cheap one-model alternative to rank 1 when the scoring budget matters.

---

### Rank 5: KL trust-region / prequential acceptance rule for the canary

**Math.**
- The natural-gradient view: ½ Δᵀ F Δ ≈ E_x KL(p_θ(·|x) ‖ p_{θ+Δ}(·|x)). The EWC penalty is therefore a soft KL trust region measured on old data.
- A principled acceptance rule replaces "canary recall may drop at most δ" with a test of predictive evidence. Hold out the latest 10 % of the current experience. Accept θ_new over θ_old if the mean paired difference D = s_old(x) − s_new(x) of trimmed surprisal on the held-out normals is positive. Use a sequential e-value or paired sign test.
  - This is a Bayes-factor / prequential comparison: it uses the same quantity that defines the anomaly score.
- Optionally also cap the update size by KL: reject if E_x KL(p_new ‖ p_old) on the canary normals exceeds κ (TRPO-style).
- This explains rollbacks with a likelihood argument instead of a heuristic recall threshold, and it is label-free.

**Expected effect.** Small on AUPRC; rollbacks are rare (0-0.4 per run). The value is mainly conceptual and for governance.

**Cost.** One extra scoring pass on about 900 records per experience, seconds.

**Implementation.** `governance.py: CanaryGovernor.commit`, a new `rule="prequential"` branch, about 30 lines.

---

## 2. Evaluated and not recommended

| Method | Verdict | Reason |
|---|---|---|
| VCL, mean-field variational continual learning (Nguyen et al. 2018) | Not now | Doubles the parameters (mean, variance); MC sampling in training costs 2-5× per step, so 1-3 h per run on this CPU. Mean-field BNNs tend to underfit. Rank 2 (Laplace) gets the same recursive-posterior benefit at no training cost. |
| MC dropout for epistemic uncertainty (Gal & Ghahramani 2016) | Tested, rejected | No AP gain (Δ about 0, mixture −0.002 / −0.024); the Jensen gap alone has AP 0.31. Dropout 0.1 is too narrow a posterior. |
| Deep ensembles, K fresh seeds (Lakshminarayanan et al. 2017) | Only as a control | K× training cost. Rank 1 gives a free temporal ensemble. A 2-seed same-arm ensemble is still the needed control to separate diversity from ensembling (report 16, caveat b). |
| Weight merging P ↔ continual, task arithmetic (Ilharco et al. 2023) | Rejected | No linear mode connectivity: interpolation collapses to AP about 0.1. |
| Full BMA posterior weights over versions | Rejected | Collapses to one version with about 9k records per experience (Minka). Use uniform or switching weights. |
| PAC-Bayes bounds for fusion | Qualitative only | Bounds on a 0.3 % class with 20 positives per experience are vacuous. The Gaussian-copula SNR formula (rank 3) explains the fusion gain with measured numbers instead. |
| Natural-gradient / K-FAC optimizer for training | Low priority | AdamW already preconditions diagonally. The problem is the posterior *scale* and the missing *prior precision* (rank 2), not the optimizer geometry. |

## 3. Suggested order (no seeds 20-27 involved)

1. **Rank 1 on saved versions of all 8 seeds 10-17** (E, F, and the O1 arms). Scoring only, about 15-30 min per city single-thread. If the +0.03 holds, pre-register it as a scoring rule.
2. **Rank 2 λ / γ grid, selected by the prequential trimmed log-loss on E2-E4**: 6 runs per city, each 20-40 min. Then pre-register the chosen setting.
3. **Ranks 3-4**: seconds of computation; write the math into the report's method / discussion section.

## References (verified by web search in this session unless marked)

- Kirkpatrick et al. (2017). Overcoming catastrophic forgetting in neural networks. PNAS 114(13):3521-3526. https://arxiv.org/abs/1612.00796
- Huszár (2018). Note on the quadratic penalties in elastic weight consolidation. PNAS 115(11):E2496-E2497. https://arxiv.org/abs/1712.03847
- Schwarz et al. (2018). Progress & Compress: a scalable framework for continual learning. ICML, PMLR 80:4528-4537. https://arxiv.org/abs/1805.06370
- Ritter, Botev, Barber (2018). Online structured Laplace approximations for overcoming catastrophic forgetting. NeurIPS 31. https://arxiv.org/abs/1805.07810
- Nguyen, Li, Bui, Turner (2018). Variational continual learning. ICLR. https://arxiv.org/abs/1710.10628
- Kunstner, Balles, Hennig (2019). Limitations of the empirical Fisher approximation for natural gradient descent. NeurIPS 32. https://arxiv.org/abs/1905.12558
- Immer et al. (2021). Scalable marginal likelihood estimation for model selection in deep learning. arXiv:2104.04975 (ICML 2021 venue not confirmed in search).
- Daxberger et al. (2021). Laplace Redux: effortless Bayesian deep learning. NeurIPS 34. https://arxiv.org/abs/2106.14806
- Matena & Raffel (2022). Merging models with Fisher-weighted averaging. NeurIPS 35. https://arxiv.org/abs/2111.09832
- Frankle, Dziugaite, Roy, Carbin (2020). Linear mode connectivity and the lottery ticket hypothesis. ICML, PMLR 119:3259-3269. https://arxiv.org/abs/1912.05671
- Izmailov et al. (2018). Averaging weights leads to wider optima and better generalization. UAI, PMLR R16. https://arxiv.org/abs/1803.05407
- Wortsman et al. (2022). Model soups. ICML, PMLR 162:23965-23998. https://arxiv.org/abs/2203.05482
- Ilharco et al. (2023). Editing models with task arithmetic. ICLR. https://arxiv.org/abs/2212.04089
- Lakshminarayanan, Pritzel, Blundell (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. NeurIPS. https://arxiv.org/abs/1612.01474
- Wilson & Izmailov (2020). Bayesian deep learning and a probabilistic perspective of generalization. NeurIPS. https://arxiv.org/abs/2002.08791
- Gal & Ghahramani (2016). Dropout as a Bayesian approximation. ICML, PMLR 48:1050-1059. https://arxiv.org/abs/1506.02142
- Minka (2000; PDF dated 2002). Bayesian model averaging is not model combination. https://tminka.github.io/papers/minka-bma-isnt-mc.pdf
- Ash & Adams (2020). On warm-starting neural network training. NeurIPS 33. https://arxiv.org/abs/1910.08475
- Dawid (1984). Statistical theory: the prequential approach. JRSS A 147(2):278-292.
- Heard & Rubin-Delanchy (2018). Choosing between methods of combining p-values. Biometrika 105(1):239-246. https://arxiv.org/abs/1707.06897
- Vovk & Wang (2020). Combining p-values via averaging. Biometrika 107(4):791-808. https://arxiv.org/abs/1212.4966
- **Unverified (not searched):**
  - Herbster & Warmuth, "Tracking the best expert";
  - van Erven, Grünwald, de Rooij, "Catching up faster by switching sooner" (search returned nothing);
  - Birnbaum (1954), as cited via Heard & Rubin-Delanchy;
  - beta-uniform mixture for p-values (Pounds & Morris 2003).
