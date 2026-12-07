# Research agent 23: geometry, linear algebra, kernels and optimal transport for Control Tower

Role: a mathematician working in geometry, linear algebra and optimal transport. No repo file was edited, and nothing under `results/clean_test2/`, `results/test2_tuning/` or seeds 20-27 was read. `run_queue.py` and `run_pipeline.py` were not run.

Every number in this report is **EXPLORATORY**:
- It comes from seeds 10 and 11 only (seed 10 alone where marked), and those seeds have already been seen.
- Each value is the mean over E5-E10, given as all / global / local.
- Every scorer is label-free and is fitted on E1..E_{e-1} before it scores E_e.
- Experiences are rebuilt exactly as in `run_pipeline.py` (`build_experiences` + `build_canary`, label-free cache). Each script asserts that the indices match the saved `results/clean_test/scores/*.npz`.
- All runs used OMP_NUM_THREADS=1 and took about 2-8 minutes each.

Scripts (scratchpad, not repo), all in `<scratchpad>/research/m23/`:
- `m23.py`: low-rank correspondence-analysis smoothing, entropic-OT / soft-kNN score, latent Mahalanobis (Ledoit-Wolf).
- `m23b.py`: spectral (Fiedler) record-graph scores.
- `m23c.py`: whitened pair-evidence vector (per-pair conformal p, Gaussian copula plus Ledoit-Wolf Mahalanobis, GLS).
- `m23d.py`: weight interpolation between the continual model (F) and the periodic model (P).

## 0. Bottom line

The reference point is the best count-based fusion so far (report 18): min-p[neural, exact amount tail, OE_max]. On seeds 10-11:
- Philadelphia: P-based 0.784, F-based 0.788.
- Chicago: P-based 0.895, F-based 0.888.

**None of the six geometric or spectral families I tested beat it once fused with the neural score.** Three of them fail for a clear structural reason, and that reason is the main finding:

> The local anomalies are, by construction, *mixtures of common values taken from different departments*. Every method that smooths the co-occurrence geometry treats such a record as "between known clusters", and therefore as plausible. These methods are low-rank completion, spectral embeddings, kernel and OT neighbourhoods, and the 32-d latent. The only things that catch these anomalies are exact zero-count pair evidence (OE) and a model that is not smoothed (the fresh periodic network).

So my ranked list contains:
- one cheap method that is mixed but promising: whitened pair evidence;
- one diagnostic that is useful for the report: linear mode connectivity between the continual and fresh models;
- several **negative results that are worth reporting** because they rule out obvious "more maths" directions.

## 1. Ranked proposals

### Rank 1: Whitened pair-evidence vector (Ledoit-Wolf Mahalanobis on the OE vector), as a Chicago-type component. Mixed; worth one pre-registered secondary test.

**Maths.**
- For a record x, build the vector of pair evidence over all field pairs, v(x) = (OE_ab(x))_{a<b} in R^{F(F-1)/2}. That is 21 dimensions for Philadelphia and 28 for Chicago (7-8 fields including the binned amount), with OE_ab = log((c_a c_b/n + 1)/(c_ab + 1)).
- OE_max = max_ab v_ab uses only the largest coordinate, so it ignores two things:
  - (i) the pairs have different null scales: a high-cardinality pair such as vendor × contract fires on normal records far more often than dept × vendor;
  - (ii) the pairs are strongly correlated: one rare but legitimate vendor fires every vendor-pair together, in a typical pattern.
- Fix:
  - Estimate the mean μ and covariance Σ of v on a calibration sample C of past records, scored **leave-one-out** (each record removed from its own counts, as in report 18 §4, so C is exchangeable with new records).
  - Use the Ledoit-Wolf shrinkage Σ̂ = (1-ρ)S + ρ(tr S/d)I, which is needed because coordinates of v are nearly collinear.
  - Score s(x) = (v-μ)^T Σ̂^{-1} (v-μ).
- A variant replaces each coordinate by its Gaussian-copula normal score Φ^{-1}(1 - p_ab(x)), with p_ab the conformal p-value of coordinate ab, and keeps only positive deviations (r⁺ = max(r, 0), s = r⁺ᵀ Σ̂^{-1} r⁺).
- Geometrically, s is the squared distance in the metric that makes the null pair-evidence cloud isotropic. A normal record with one rare vendor moves along the cloud's principal direction, which is cheap in this metric. A local anomaly breaks an atypical *set* of pairs, which is expensive.

**EXPLORATORY (seeds 10-11):**

| Scorer | Chicago all (glob/loc) | Philadelphia all (glob/loc) |
|---|---|---|
| OE_max (report 18) | 0.545 (0.090/0.893) | 0.526 (0.122/0.786) |
| OE_sum+ | 0.471 (0.067/0.771) | 0.497 (0.023/**0.900**) |
| **OE Mahalanobis, LW** | **0.741 (0.436/0.914)** | 0.464 (0.048/0.770) |
| copula Mahalanobis, one-sided | 0.749 (0.561/0.822) | 0.452 (0.049/0.741) |
| per-pair conformal, Fisher | 0.599 (0.299/0.743) | 0.614 (0.138/0.894) |
| per-pair conformal, Bonferroni min | 0.554 (0.217/0.692) | 0.405 (0.131/0.502) |
| GLS / correlated Stouffer, 1ᵀΣ̂⁻¹r/√(1ᵀΣ̂⁻¹1) | 0.636 (0.436/0.749) | 0.310 (0.065/0.472) |
| min-p[P, tail, OE_max] | **0.895** (0.851/0.837) | 0.784 (0.631/0.718) |
| min-p[P, tail, copula-Maha+] | 0.881 (0.869/0.779) | 0.741 (0.596/0.651) |
| min-p[P, tail, OE_sum+] | 0.847 | **0.801** (0.649/0.737) |
| min-p[F, tail, per-pair Fisher] | 0.825 | 0.801 (0.684/0.714) |
| min-p[F, tail, OE_sum+] | 0.842 | **0.813** (0.689/0.742) |

**Reading.**
- On its own, whitening lifts the Chicago count score from 0.545 to 0.741, with local AP 0.914, the highest local AP of any scorer I saw. It also recovers a large part of the global signal without any amount term.
- In Philadelphia, whitening hurts, and the plain sum OE_sum+ is the best local scorer.
- After fusion with the network and the amount tail, the gain disappears in Chicago (0.881 vs 0.895).
- In Philadelphia, "sum-type" pair evidence (OE_sum+ or per-pair Fisher) beats OE_max inside the min-p fusion by about +0.02. That is smaller than the seed sd (0.02-0.03) with n = 2 seeds.
- **No variant wins in both cities.** I do not recommend replacing OE_max in a confirmatory arm.
- If the team wants one mathematically principled "next" component, pre-register **min-p[nn, tail, OE_sum+]** as a secondary arm. The underlying tension is the choice of aggregation over pairs: max vs sum, i.e. an ℓ∞ vs ℓ1 norm of the positive part of v. Philadelphia's local anomalies break many pairs at once, which favours ℓ1. Chicago's low-cardinality date fields make ℓ1 noisy, which favours ℓ∞. A principled compromise is the ℓ_p norm ‖v⁺‖_p with p fixed in advance (for example p = 4). I have **not tested** it, and any choice of p made on seeds 10-17 would be tuning.

**Benchmark matching (flag).** All OE-based scores, whitened or not, detect exactly what the injection does (values copied across departments). The covariance is fitted on normal records only, so it is label-free, but the gain depends on the injection.

**Cost.**
- Building v for about 9k records plus 20k LOO calibration records is about 21-28 sparse lookups per record, a few seconds.
- The LW fit on 20k × 28 is milliseconds.
- Implementation: `fusion.py`, `CountScorer.oe_vector(idx, loo=False)` (refactor of `oe_max`), plus `oe_whitened(cal_idx)` with `sklearn.covariance.LedoitWolf`, about 30 lines.

### Rank 2: Linear mode connectivity between the continual model and the fresh model (weight interpolation / task arithmetic). A diagnostic for the report, not a method.

**Maths.**
- For two parameter vectors θ_F (continual system after E_{e-1}) and θ_P (periodic fresh model after E_{e-1}), define θ(α) = (1-α)θ_F + αθ_P.
- Score E_e with the summed masked-field surprisal of θ(α).
- The loss barrier is B = max_α L(θ(α)) - [(1-α)L(θ_F) + αL(θ_P)] (Frankle et al. 2020).
- If B ≈ 0, weight averaging (WiSE-FT, Wortsman et al. 2022) would give one model with both endpoints' strengths at a single model's cost. That would be cheaper than the two-system score fusion of report 16, which was the best but twice as expensive.
- Independently initialised MLPs are generally *not* linearly connected unless hidden units are first permutation-aligned (Git Re-Basin, Ainsworth et al. 2023: weight matching solves a linear assignment problem per layer).
- I also tested the within-trajectory path θ_F(e) to θ_F(e-1), which is a one-step EMA.

**EXPLORATORY (Philadelphia, seed 10), details in §3:**
- On the F → P path, AP falls from 0.745 at the F end to 0.147 at α = 0.5 and comes back to 0.752 at the P end.
- The median surprisal on normal records rises from 6 to 28 nats at the midpoint, so there is a large barrier.
- On the F_e → F_{e-1} path, AP stays flat between 0.723 and 0.757.

**Implication.**
- If the barrier is large, which is what theory predicts for independent inits, report that "averaging the continual and fresh models" is not possible without alignment. Score-level fusion (report 16) is then the right level.
- Permutation alignment (weight matching) is about 50 lines. On these MLPs (256-128-32 encoder) it is cheap: one Hungarian assignment per layer on a 256 × 256 matrix.
- Not recommended unless the team wants a single-model story.

### Rank 3 (negative, report it): low-rank (correspondence-analysis) completion of the pair contingency tables.

**Maths.**
- For each field pair (a, b), let P be the K_a × K_b table of past joint frequencies, with margins r, c.
- Correspondence analysis takes the truncated SVD of the standardised residual S = D_r^{-1/2}(P - rcᵀ)D_c^{-1/2}. By Eckart-Young in the χ² metric, this gives the best rank-k approximation P̂ = rcᵀ + D_r^{1/2} U_k Σ_k V_kᵀ D_c^{1/2}.
- I computed it with a randomized SVD with 4 power iterations (Halko, Martinsson & Tropp 2011), because ARPACK did not converge on the 2000 × 2000 Chicago tables.
- Score: OE with the observed count replaced by n·P̂_ab ("pure") or by max(c_ab, n·P̂_ab) ("max"). The aim was to remove false alarms from plausible but unseen pairs, which is report 18's risk (a), the source of OE's false positives.
- Robust PCA (Candès et al. 2011, L + S with ‖L‖_* + λ‖S‖_1) is the ℓ1 analogue. On count tables, a local anomaly adds a count of **1** to a cell, which is not "sparse and large", so Principal Component Pursuit cannot isolate it. RPCA is the wrong noise model here. The CA/Poisson residual is the right one, and it still fails, as follows.

**EXPLORATORY (seed 10):**

| | Chicago local AP | Philadelphia local AP |
|---|---|---|
| OE_max (raw counts) | 0.850 | 0.777 |
| rank-2, "max" | 0.812 | 0.478 |
| rank-5, "max" | 0.848 | 0.699 |
| rank-10, "max" | 0.858 | 0.760 |
| rank-5, "pure" | 0.826 | 0.459 |

**Why it fails.**
- A local anomaly's vendor comes from department Y and its other fields from departments Z, W.
- The low-rank model represents each value as a mixture of a few "department-like" factors. Common values (fiscal month, check year, voucher prefix, common sub-object codes) load on many factors.
- So P̂ assigns positive mass to almost any combination of common values. Smoothing raises the predicted count of the anomalous pair as much as that of a legitimate rare pair.
- The local-anomaly signal *is* the exact zero. Any rank-k smoothing with k < rank(P) erodes it, and AP rises back toward raw OE only as k grows.
- The same argument rules out tensor CP/Tucker smoothing of vendor × dept × experience tables for scoring (Kolda & Bader 2009). Those tables are useful only as a drift *summary*, not as a scorer.

**Recommendation:** do not use low-rank completion for scoring. It is a useful sentence in the report's Discussion: the benchmark's local anomalies are "off-support but in the convex hull".

### Rank 4 (negative): spectral record-graph score (algebraic connectivity).

**Maths.**
- For each record, build the F × F graph with weights W_ab(x) = association of (x_a, x_b) in past counts. I tried four weightings: binary seen, Ochiai c_ab/√(c_a c_b), max conditional c_ab/min(c_a, c_b), and min(1, c_ab/E_ab).
- Score s(x) = -λ_2(L_x), the Fiedler value of the combinatorial or normalised Laplacian (Fiedler 1973).
- Rationale: a normal record with one unseen pair loses one edge and stays connected, while a mixture of departments splits into weakly connected blocks.

**EXPLORATORY (seeds 10-11):** every variant scored local AP ≤ 0.60 in Philadelphia and ≤ 0.32 in Chicago, and it *hurt* every fusion (Philadelphia 0.784 → 0.48-0.69; Chicago 0.895 → 0.54-0.70).

**Why it fails.**
- λ_2 confounds *rarity* with *incoherence*: a record with a rare vendor has small weights on all vendor edges, so it is nearly disconnected too.
- The low-cardinality fields (month, year, fm, voucher prefix) are shared by all departments and connect every block. Local anomalies therefore stay connected.

Not recommended.

### Rank 5 (negative): geometry of the masked model's 32-d latent (Mahalanobis, Ledoit-Wolf; class-conditional by department, Lee et al. 2018).

**EXPLORATORY (seed 10, periodic model v_{e-1}, 20k past records for μ and Σ):**
- Philadelphia: latent Mahalanobis AP 0.002, department-conditional 0.003.
- Chicago: 0.003 and 0.041.
- The base rate is about 0.002-0.004, so the latent distance is at chance or **inverted**.

**Why.**
- With the Adam + L2 optimizer, embedding rows of rare and unseen values decay to about 0 (report 17 §1.1). Global anomalies (new vendor, `__OTHER__`, rare field) and many local ones therefore map to the *centre* of the latent cloud.
- The model's evidence is in the decoder's conditionals, not in the encoder geometry.

This settles report 18's untested "latent density" idea: **do not add it.**

### Rank 6 (negative): entropic OT score of a record to the reference measure.

**Maths.**
- The semi-discrete entropic transport cost of the Dirac δ_x to the empirical past measure μ = (1/m)Σ_j δ_{y_j} is W_ε(δ_x, μ) = -ε log (1/m) Σ_j exp(-d(x, y_j)/ε). This is a soft-min (c-transform) of the ground cost.
- Ground cost: Hamming distance over all fields; m = 20k past records; ε = 0.5.

**EXPLORATORY (seed 10):**

| | all | global | local |
|---|---|---|---|
| Chicago, OT score | 0.216 | 0.256 | 0.120 |
| Chicago, 1-NN Hamming | 0.218 | – | 0.230 |
| Philadelphia, OT score | 0.057 | – | – |
| Philadelphia, 1-NN Hamming | 0.145 | – | – |

Adding it to the min-p fusion cost about 0.1-0.2 AP.

**Why.** Same reason as Rank 3: a local anomaly is at Hamming distance 2-4 from many normal records (it shares common values with each source department), and many normal records are just as far. Kernel or one-class methods with a Hamming or one-hot RBF kernel are monotone functions of the same distances, so I expect the same failure and did not run them.

### Not recommended (reasoned, not run)

- **OT / Sinkhorn drift gate in place of MMD** (Cuturi 2013; sliced Wasserstein, Bonneel et al. 2015).
  - The drift in this benchmark is a change of department mix plus vendor turnover.
  - On a categorical space with no natural ground metric, W_1 with a 0/1 cost equals total variation. A learned metric on the latent would inherit Rank 5's collapse.
  - MMD with a characteristic kernel already detects the change. The gate's problem is *what to do* after detection, not detection power.
  - Use OT only for **reweighting**, and only if it is needed: the department-mix density ratio w(dept) = share_test/share_cal (report 18 §4) is the closed-form solution here, and Sinkhorn adds nothing.
- **Kernel mean embeddings and Nyström sketches for streaming.** The fit sets are small (≤ 80k records) and exact counts are cheap, so sketching buys nothing. Count-min sketches would matter only at production scale.
- **Fisher-geometry / natural-gradient continual learning.** This is covered by report 17 (EWC statistics, Laplace-consistent λ).

## 2. What this means for the project

1. The remaining gap to a near-perfect score is **not** a geometry problem.
   - Global anomalies are solved by the exact amount tail (Chicago global AP 0.85-0.88 after fusion).
   - Local anomalies are solved by exact zero-count pair evidence plus the periodic network.
   - Smoothing geometries (low-rank, spectral, latent, OT, kernels) actively destroy the local signal. This is a principled negative result for the Discussion: "the injected local anomalies are off-support but inside the convex hull of normal data; any method that interpolates the support (low-rank, kernel, latent, transport) treats them as normal."
2. **Real-world caveat.** Real collusive fraud (a vendor booked to the wrong department) has the same "off-support, in-hull" geometry. That makes the negative result likely to transfer and is more than benchmark matching. The *strength* of OE on this benchmark is, however, inflated by the injection's independent per-field copying.
3. The single cheap secondary arm worth pre-registering: **min-p[nn, tail, OE_sum+]**, with nothing tuned. It is a one-line change of OE aggregation from ℓ∞ to ℓ1. It helped Philadelphia by about +0.02-0.03 and cost Chicago about 0.04-0.05 on seeds 10-11. Expect a city-dependent sign, and say so in advance.

## 3. Weight-interpolation results (`m23d.py`, Philadelphia seed 10)

θ(α) = (1-α)θ_A + αθ_B. Scores are raw summed field surprisal, with no feedback reranking. Values are mean AP over E5-E10 on one seed, so EXPLORATORY.

| α | F → P: AP | F → P: median normal surprisal (nats) | F_e → F_{e-1}: AP |
|---|---|---|---|
| 0.00 | 0.745 | 6.01 | 0.745 |
| 0.25 | 0.438 | 21.65 | 0.755 |
| 0.50 | **0.147** | **28.47** | 0.757 |
| 0.75 | 0.510 | 17.22 | 0.750 |
| 1.00 | 0.752 | 4.56 | 0.723 |

**There is a large loss barrier between the continual model and the fresh model.** The median surprisal on normal records rises from about 5 to 28 nats at the midpoint, and AP collapses to 0.15. This is what theory predicts for independent initialisations, because the two networks' hidden units are permuted relative to each other.

Conclusions:
- (a) Naive weight averaging, WiSE-FT or a model soup of the two systems is impossible. Combining the two systems must happen at the score level, which is what report 16 does.
- (b) A single-model merge would first need permutation alignment (Git Re-Basin weight matching), at about 50 lines. Untested.
- (c) Along the continual system's own trajectory (F after E_e vs after E_{e-1}) the path is flat: AP stays between 0.745 and 0.757. A midpoint average is +0.01, within noise. This is the EMA / weight-averaging idea of report 17 Rank 5, and it gives at most a small gain.

This is a clean, cheap figure for the report's Discussion of why the system uses score fusion and not model averaging.

## References (verified by web search, 2026-12-06)

- Candès, Li, Ma, Wright (2011). Robust principal component analysis? *J. ACM* 58(3), art. 11. doi:10.1145/1970392.1970395.
- Halko, Martinsson, Tropp (2011). Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review* 53(2):217-288.
- Greenacre (2017). *Correspondence Analysis in Practice*, 3rd ed. Chapman & Hall/CRC.
- Levy, Goldberg (2014). Neural word embedding as implicit matrix factorization. NIPS 27. This is the basis for (shifted) PMI being the matrix that low-rank co-occurrence models factorize.
- Fiedler (1973). Algebraic connectivity of graphs. *Czech. Math. J.* 23(98):298-305.
- Ledoit, Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Anal.* 88(2):365-411.
- Lee, Lee, Lee, Shin (2018). A simple unified framework for detecting out-of-distribution samples and adversarial attacks. NeurIPS 2018.
- Cuturi (2013). Sinkhorn distances: lightspeed computation of optimal transport. NIPS 26:2292-2300.
- Bonneel, Rabin, Peyré, Pfister (2015). Sliced and Radon Wasserstein barycenters of measures. *J. Math. Imaging Vis.* 51(1):22-45.
- Frankle, Dziugaite, Roy, Carbin (2020). Linear mode connectivity and the lottery ticket hypothesis. ICML, PMLR 119:3259-3269.
- Ainsworth, Hayase, Srinivasa (2023). Git Re-Basin: merging models modulo permutation symmetries. ICLR 2023.
- Wortsman et al. (2022). Robust fine-tuning of zero-shot models (WiSE-FT). CVPR 2022:7959-7971.
- Kolda, Bader (2009). Tensor decompositions and applications. *SIAM Review* 51(3):455-500. **Not re-verified in this session; standard reference.**
