# 07 — Ensembles and hybrid architectures (Research Agent 7)

Scope: (1) why `fused` underperforms `field_surprisal`; (2) a literature survey with verified citations; (3) two
low-training ensemble/hybrid candidates with math, cost and falsification criteria.

Everything marked **[probe]** was measured by me with short read-only scripts against the *existing* saved scores
(`results/final/scores/*.npz`) and checkpoints (`results/final/versions/*.pt`); no training, nothing written in the
repository. Scripts and raw outputs: `...\scratchpad\research\probe07\` (`probe.py`, `probe3.py`, `probe4.py`,
`cities.csv`, `elliptic.csv`, `snap_*.csv`, `fused_*.csv`). **Caveats on every probe number:** seeds 0–4 are already
contaminated by repeated inspection; I tried about 7 combination rules, so the best one is chosen after the fact; the
snapshot probe uses a subsample (see §3.2). These are hypotheses to confirm on fresh seeds, **not** project results.

---------------------------------------------------------------------------------------------------------------

## 1. Why the fused score (0.46 / 0.51) is worse than field surprisal alone (0.60 / 0.94)

`scoring.fused` = mean of three calibrated percentile ranks `percentile_rank(score, calibration)` with a calibration
set of 10,000 past records (half of a 20k subsample; the other half is the kNN reference).

### 1.1 Theory: averaging a strong detector with weak ones
Model each detector *i* score, for normals, as having mean 0 and unit variance and for anomalies mean shift *d_i*
(its separability, d′). For equal weights w = 1/m and pairwise correlation ρ among the noise terms,

  d′_avg = (Σ_i d_i) / sqrt(m + m(m−1)ρ).

For two detectors the average beats the strong one (d₁) only if

  d₂ > d₁ · ( sqrt(2(1+ρ)) − 1 ),  i.e. d₂ > 0.41·d₁ when ρ = 0, and d₂ > d₁ when ρ → 1.

The optimal linear weights are w ∝ Σ⁻¹d (Fisher discriminant), i.e. roughly proportional to each detector's own
separability; equal weights are only optimal when detectors are equally good. This is the classic bias–variance
reading of outlier ensembles (Aggarwal & Sathe 2015): averaging reduces *variance* across comparably accurate members,
but cannot remove the *bias* introduced by an inaccurate member; follow-up work (DCSO, LSCP; Rayana & Akoglu 2016) makes
the same point — "naively" combining all detectors includes inaccurate ones and hurts. In the project, the weak members
are very weak relative to surprisal (AUPRC 0.07 kNN, 0.38 recon vs 0.60 surprisal, chance ≈ 0.003), and their noise
is only moderately correlated with surprisal (Spearman 0.36–0.73 **[probe]**), so the condition above fails.

### 1.2 The extreme-tail effect (why the loss is so large)
AUPRC at prevalence ≈ 0.2 % is decided almost entirely in the top ~1 % of the ranking. A weak detector does give
anomalies a high rank on average — **[probe]** median calibrated rank of anomalies under latent kNN is 0.93–0.94 — but
6–7 % of normals (≈ 600 records per experience) are above that, so its contribution to the mean rank of a normal record
is large noise exactly where precision is measured. Averaging ranks moves hundreds of normals above anomalies that
surprisal had already isolated.

### 1.3 The rank transformation itself loses tail information
Percentile rank against 10,000 calibration records saturates: **[probe]** 21 % of injected anomalies (Phil and Chicago,
seed 0, E5–E10) have a surprisal above *every* calibration record (rank = 1.0, tied), and resolution is 10⁻⁴ elsewhere.
The magnitude by which an anomaly exceeds the normal range — the most useful information — is discarded and the ties are
broken by the weak members.

**[probe] decomposition** (seed 0, E5–E10, the `full` run's model in effect, re-running `controltower.scoring`):

| Score | Phil AUPRC | Chicago AUPRC |
|---|---|---|
| field surprisal (raw) | 0.595 | 0.940 |
| surprisal after percentile-rank transform only | 0.532 | 0.923 |
| mean rank (surprisal, recon) | 0.457 | 0.801 |
| mean rank (surprisal, recon, kNN) = `fused` | 0.457 | 0.581 |
| max rank of the three | 0.416 | 0.841 |
| mean of z-scores (calibration mean/std) of the three | 0.572 | 0.911 |

Reading: ~10–15 % of the loss on Phil comes from the rank transform (saturation), the rest from equal-weighting weak
members; z-score averaging keeps magnitudes and loses much less, but still does not beat surprisal alone. Conclusion
for the report: *the fused score is a textbook case of unweighted combination of a strong and two weak detectors; no
unsupervised combination of these three is expected to beat surprisal because the other two carry little independent
signal at the extreme tail.* (Kriegel et al. 2011 and Schubert et al. 2012 discuss that score scales must be unified
before combining and that useful ensemble members must be both accurate and diverse.)

Elliptic is a different failure: all scorers are ≈ 0.08 (below chance 0.128) and highly correlated with each other
(Spearman 0.80–0.90 between `full_ewc`, `quarterly` and `iforest` **[probe]**); no combination can fix an inverted
signal (every combination I tried stayed 0.074–0.080 **[probe]**).

---------------------------------------------------------------------------------------------------------------

## 2. Literature survey (all verified on the paper's page / DBLP / arXiv / publisher, Dec 2026)

| Ref | Verified bibliographic data | Relevance here |
|---|---|---|
| Aggarwal & Sathe, "Theoretical Foundations and Algorithms for Outlier Ensembles" | SIGKDD Explorations 17(1):24–47, 2015, doi:10.1145/2830544.2830549 (DBLP) | bias–variance theory of outlier ensembles; averaging vs maximisation trade-off; better subsampling/feature bagging. Explains §1. Book version: *Outlier Ensembles: An Introduction*, Springer 2017, doi:10.1007/978-3-319-54765-7. |
| Zimek, Campello & Sander, "Ensembles for unsupervised outlier detection: challenges and research questions" | SIGKDD Explorations 15(1):11–22, 2013 (DBLP) | position paper: accuracy + diversity of members, score normalisation, combination. |
| Kriegel, Kröger, Schubert & Zimek, "Interpreting and Unifying Outlier Scores" | SDM 2011, pp. 13–24, doi:10.1137/1.9781611972818.2 | convert heterogeneous scores to [0,1] probabilities before combining (alternative to rank averaging). |
| Schubert, Wojdanowski, Zimek & Kriegel, "On Evaluation of Outlier Rankings and Outlier Scores" | SDM 2012, pp. 1047–1058, doi:10.1137/1.9781611972825.90 | similarity of detectors; ensemble member selection; members should have uncorrelated errors. |
| Lazarevic & Kumar, "Feature bagging for outlier detection" | KDD 2005, pp. 157–166, doi:10.1145/1081870.1081891 | base detector on random feature subsets, combine. Analogue here: surprisal over random field subsets (future work). |
| Rayana & Akoglu, "Less is More: Building Selective Anomaly Ensembles" | ACM TKDD 10(4):42, 2016 (arXiv 1501.01924) | SELECT: selecting members beats combining all; diversity-only selection did poorly. Supports dropping weak members. |
| Zhao, Nasrullah, Hryniewicki & Li, "LSCP: Locally Selective Combination in Parallel Outlier Ensembles" | SDM 2019, pp. 585–593 (DBLP; arXiv 1812.01528) | per-test-point dynamic selection of members using a pseudo ground truth in a local region. With one dominant member it would mostly select surprisal; cost of kNN local regions is non-trivial. Not recommended now. |
| Zhao et al. (Y. Zhao, X. Hu, … L. Akoglu), "SUOD: Accelerating Large-Scale Unsupervised Heterogeneous Outlier Detection" | MLSys 2021 (arXiv 2003.05731) | system for training/predicting many heterogeneous detectors fast (projection, model approximation, load balancing). Only relevant if we ever ran a large heterogeneous pool; not our bottleneck. |
| Zhao & Hryniewicki, DCSO (arXiv 1911.10418) | arXiv only, venue **unverified** | states that combining all detectors includes inaccurate ones → higher bias. Cite only as arXiv. |
| Dwork, Kumar, Naor & Sivakumar, "Rank aggregation methods for the Web" | WWW 2001, pp. 613–622, doi:10.1145/371920.372165 | rank aggregation (Borda, Markov-chain, Kemeny-optimal); background for rank-based fusion. |
| Huang, Li, Pleiss, Liu, Hopcroft & Weinberger, "Snapshot Ensembles: Train 1, get M for free" | ICLR 2017 (arXiv 1704.00109) | ensemble of checkpoints from one training run at no extra training cost — the direct analogue of our saved versions. |
| Laine & Aila, "Temporal Ensembling for Semi-Supervised Learning" | ICLR 2017 (arXiv 1610.02242) | consensus of a network's predictions across training epochs (exponential moving average of outputs). Analogue: EMA of version scores. |
| Izmailov, Podoprikhin, Garipov, Vetrov & Wilson, "Averaging Weights Leads to Wider Optima and Better Generalization" (SWA) | UAI 2018, PMLR R16:875–884 (arXiv 1803.05407) | weight averaging ≈ ensemble at the cost of one model. |
| Wortsman et al., "Robust fine-tuning of zero-shot models" (WiSE-FT) | CVPR 2022, pp. 7959–7971 (arXiv 2109.01903) | interpolating old and fine-tuned weights improves robustness under shift at no extra cost — weight-space version of "old + new model". |
| Kolter & Maloof, "Dynamic Weighted Majority: An Ensemble Method for Drifting Concepts" | JMLR 8:2755–2790, 2007 | drift ensembles: add/remove/weight experts by performance. |
| Elwell & Polikar, "Incremental Learning of Concept Drift in Nonstationary Environments" (Learn++.NSE) | IEEE TNN 22(10):1517–, 2011 | one member per batch, time-adjusted weighted vote, keeps old members (handles recurring regimes). |
| Ramesh & Chaudhari, "Model Zoo: A Growing 'Brain' That Learns Continually" | ICLR 2022 (arXiv 2106.03027) | continual learning by growing an ensemble of small models, one per episode. |

Not found / not used as evidence: no verified paper that ensembles *continual* model versions specifically for
*anomaly detection* on tabular streams; I state this as a gap, not as a claim of novelty (a dedicated search was not
exhaustive).

---------------------------------------------------------------------------------------------------------------

## 3. Two candidates (no or little extra training)

Notation: experience E_x is scored as a batch (the pipeline's predict-then-learn already scores a whole experience
at once), so within-experience rank r_j(i) = rank of record i under scorer j / n is admissible at deployment time.
Recommended combiner: **rank mean, members of comparable accuracy only** (§1).

### 3.1 Candidate A — Hybrid "continual + periodically retrained" score (Ours+EWC ⊕ Periodic)

  s_A(i) = ½ [ r_cont(i) + r_per(i) ],

r_cont = Ours+EWC final score (after feedback re-rank), r_per = periodic-retraining model in effect (fresh model on all
data after E1, E4, E7). Both members are already strong and moderately diverse (Spearman 0.59 Chicago, 0.69 Phil
**[probe]**) — the regime where averaging is predicted to help (§1.1), unlike `fused`.

**[probe] result (5 seeds, saved scores, zero compute):**

| | Phil AUPRC | Phil AV@80 | Chic AUPRC | Chic AV@80 |
|---|---|---|---|---|
| Ours+EWC | 0.720 | 0.61 % | 0.892 | 0.30 % |
| Periodic | 0.758 | 0.43 % | 0.944 | 0.30 % |
| JEL | 0.776 | 0.42 % | 0.940 | 0.31 % |
| **A: mean rank (Ours+EWC, Periodic)** | **0.804** | **0.39 %** | **0.954** | **0.28 %** |
| max rank (Ours+EWC, Periodic) | 0.779 | 0.43 % | 0.946 | 0.28 % |
| mean rank (Ours+EWC, EWC+replay) — two continual runs | 0.756 | — | 0.925 | — |
| mean rank (Ours+EWC, Isolation Forest) — weak member | 0.580 | 3.3 % | 0.554 | 3.2 % |
| mean rank (Ours no-EWC, Periodic) | 0.779 | — | 0.911 | — |

Paired vs Periodic: +0.047 Phil (5/5 seeds), +0.009 Chicago (4/5). vs JEL: +0.029 (5/5), +0.013 (3/5). Elliptic: no
change (0.078 vs 0.080). The IF row is a clean demonstration of §1 (weak member → large loss); the last row shows that a
weaker continual member (Chicago 0.79 after feedback) drags the ensemble below Periodic alone.

*Cost:* inference 2× (negligible: seconds per experience); training = Ours+EWC + Periodic (≈ 23+30 min Phil, 19+24
Chicago per run) — i.e. **more** compute than either; this does *not* rescue the original efficiency hypothesis. Its
honest framing: "the continual model is a complementary signal to scheduled retraining; combining them gives the best
ranking we measured", and an analyst-facing design (two models already exist in many shops: production + shadow).
A cheaper variant (future work): periodic member retrained less often (e.g. only after E1 and E7).

*Falsification (pre-register before running):* run Ours+EWC and Periodic on **fresh seeds 5–9** for Philadelphia and
Chicago (≈ 2–2.5 h wall clock with 4 parallel runs; no new code except a ~30-line combiner). A is rejected if, on
fresh seeds, (a) mean paired AUPRC gain over Periodic < +0.01 on Philadelphia, or (b) it wins < 4/5 seeds on
Philadelphia, or (c) AV@80 % is worse than Periodic on either city. Chicago is expected to be near ceiling (gain may be
within noise; report, don't claim).

### 3.2 Candidate B — Temporal / snapshot ensemble of past accepted versions (zero training)

For experience E_x with accepted versions v_{x−1}, v_{x−2}, …, v_{x−K} (the canary log tells which; rolled-back
versions are excluded automatically because they are never saved):

  s_B(i) = (1/K) Σ_{k=1..K} r_{v_{x−k}}(i),  K = 3,

(or an EMA with weights ∝ β^{k−1}, the Laine & Aila analogue; or a single weight-averaged model, the SWA / WiSE-FT
analogue at 1× inference — untested). Rationale: successive fine-tuned versions are strong (all ≥ 0.85 here) and differ
by the last 30 epochs of SGD plus drift — the snapshot-ensemble regime (Huang et al. 2017); older versions also act as
a memory of past regimes (Learn++.NSE idea), which is what the canary/EWC try to protect.

**[probe] result** — EWC+replay run (no feedback, all 10 versions saved), 5 seeds, E5–E10, evaluated on a fixed
subsample per experience (all injected anomalies + 1,500 random normals; so absolute AUPRC is inflated and **only the
paired differences are meaningful**):

| | Phil AUPRC (subsample) | Chic AUPRC (subsample) | paired gain vs latest | seeds better |
|---|---|---|---|---|
| latest version only (= current method) | 0.866 | 0.968 | — | — |
| previous version only | 0.853 | 0.965 | −0.013 / −0.003 | 1 / 2 of 5 |
| mean rank, K = 2 | 0.873 | 0.974 | +0.007 / +0.006 | 5 / 5 |
| **mean rank, K = 3** | **0.880** | **0.979** | **+0.014 / +0.011** | **5 / 5** |
| mean raw surprisal, K = 3 | 0.874 | 0.976 | +0.008 / +0.008 | 5 / 5 |
| max rank, K = 3 | 0.831 | 0.954 | −0.035 / −0.014 | 0 / 0 |

Small but consistent (10/10 seed-city pairs). Max-combination hurts (as predicted: it amplifies each member's false
positives).

*Cost:* zero training; inference K× (≈ 1–3 s per experience per extra model on CPU); storage K × 6.8 MB checkpoints
(already kept). Fits in Week 5 trivially: re-scoring all 5 seeds × 2 cities of `full_ewc` or `ewc_replay` on the full
experiences is a script like `scripts/run_scoring_ablation.py` (it already loads versions via the canary log) and runs
in minutes. Interaction to check: the M4 feedback re-rank and the canary threshold must be applied to s_B, not to the
single-model score (canary threshold calibration would need ranks against the canary set).

*Falsification:* on full experiences (not subsamples), Ours+EWC re-scored with K = 3: rejected if the mean paired AUPRC
gain vs the single latest version is < +0.005 on either city, or fewer than 4/5 seeds improve on either city, or AV@80 %
gets worse. Confirmation on fresh seeds 5–9 requires the base runs (≈ 1–1.5 h for 2 cities) — then the re-score costs
minutes.

---------------------------------------------------------------------------------------------------------------

## 4. Recommendations

1. **Report-level fix (no experiment):** explain the `fused` result with §1 (unweighted average of one strong and two
   weak detectors + percentile-rank saturation) and cite Aggarwal & Sathe 2015 / Rayana & Akoglu 2016. Optionally add
   the z-score row as a one-line evidence that magnitude loss is part of the effect. Do not promote `fused`.
2. **Candidate B (snapshot ensemble)** is the best value for the time left: zero training, re-uses `results/final/versions`,
   consistent paired gain in the probe; run on full experiences for `full_ewc` and report as an ablation.
3. **Candidate A (continual ⊕ periodic)** gives the largest measured gain and the best AUPRC/AV@80 of anything in the
   tables, but costs the sum of both trainings; present as a hybrid/discussion result only after a fresh-seed check, and
   not as support for the efficiency hypothesis.
4. Do not add Isolation Forest or latent kNN to any ensemble; do not spend time on LSCP/SUOD (one dominant member; no
   compute bottleneck at inference).
