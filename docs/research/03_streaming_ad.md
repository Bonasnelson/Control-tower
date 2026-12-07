# 03 — Streaming / online anomaly detection: survey and fit to Control Tower

Research Agent 3 (streaming AD specialist). Investigation only; no repository file was changed.
Scratch artefacts (outside the repo):
- `<scratchpad>\research\scripts03\ad_pilot03.py` (+ `ad_pilot03_out.txt`)
- `<scratchpad>\research\scripts03\ad_pilot03_split.py` (+ `ad_pilot03_split_out.txt`)
- Paper PDFs/text used for verification: `<scratchpad>\research\pdfs03\`

Labels used below: **[published]** = number taken from the paper itself (verified by reading the PDF/HTML);
**[pilot]** = informal measurement made here with a throw-away script (NOT the project protocol, NOT run through
`run_pipeline.py`, on the contaminated seeds 0–4; treat as a hypothesis generator only);
**[project]** = the project's final results from the brief / `results/tables/`.

---

## 1. Survey of streaming / online detectors

### 1.1 Half-Space Trees (HS-Trees) — Tan, Ting & Liu, IJCAI 2011
- Citation (verified): S. C. Tan, K. M. Ting, T. F. Liu, "Fast Anomaly Detection for Streaming Data", IJCAI-11, pp. 1511–1516,
  DOI 10.5591/978-1-57735-516-8/IJCAI11-254. https://www.ijcai.org/Proceedings/11/Papers/254.pdf
- Idea: ensemble of random full binary trees whose structure is built **without data** (random dimension, split at
  the midpoint of a randomly perturbed work-space). Each node stores a *mass* for a reference window (r) and the
  latest window (l). Score of x in tree T = Node*.r × 2^{Node*.k}, where Node* is the deepest node reached (max depth
  or node with mass ≤ sizeLimit); ensemble score = sum over trees; low score = anomalous. After every window of ψ
  points, l replaces r (model update = swap of counts, not retraining).
- Defaults in paper: ψ = 250, maxDepth = 15, t = 25 trees, sizeLimit = 0.1ψ.
- Complexity: constant amortised time per point and constant memory (paper's claim).
- Categorical features: designed for continuous attributes; the paper itself contrasts with LOADED, "a link-based
  detector that works well on mixed (continuous and categorical) attributes", and says HS-Trees "works well for data
  with continuous attributes". Categoricals must be one-hot / frequency-encoded.
- Reported results [published, Table 2, AUC]: HSTa (with updates) HTTP .996, SMTP .875, SMTP+HTTP .996, COVERTYPE .991,
  MULCROSS .998, SHUTTLE .999; competitive with an oracle-labelled Hoeffding Tree, ~4–5× faster (e.g. HTTP 48 s vs 227 s).
- Relevance: the canonical streaming baseline reviewers expect; available in `river` (`anomaly.HalfSpaceTrees`) and
  `pysad`. Weak fit to high-cardinality categorical data (axis-parallel mass on one-hot / frequency codes behaves like
  Isolation Forest, which scores 0.21/0.20 AUPRC here [project]).

### 1.2 Robust Random Cut Forest (RRCF) — Guha, Mishra, Roy & Schrijvers, ICML 2016
- Citation (verified): PMLR 48:2712–2721. https://proceedings.mlr.press/v48/guha16.html
- Idea: random cut trees where the cut dimension is chosen with probability ∝ range ℓ_i = max x_i − min x_i, cut
  uniform in the range. Trees support exact insert/delete (sample stays distributed "as if drawn from T(S ∪ {x})").
  Score = **collusive displacement** CoDisp(x): expected change in total tree size (model complexity) when x (and its
  colluders) are removed. Streaming via reservoir/time-decayed sampling.
- Categorical features: none natively (numeric range-based cuts). Same encoding problem as HS-Trees.
- Complexity: O(log sample) expected per insert/delete per tree.
- Reported results [published, Table 1, NYC taxi with 48-dim shingles, mean (sd)]: sample 256: IF AUC 0.83, RRCF 0.86;
  positive precision IF 0.42 vs RRCF 0.87. Sample 1024: AUC IF 0.87 vs RRCF 0.90. Time-series focused evaluation.
- Relevance: low. Designed for shingled numeric/time-series streams; offers nothing for categorical combinations.

### 1.3 xStream — Manzoor, Lamba & Akoglu, KDD 2018
- Citation (verified): "xStream: Outlier Detection in Feature-Evolving Data Streams", KDD '18, pp. 1963–1972,
  DOI 10.1145/3219819.3220107. https://www.andrew.cmu.edu/user/lakoglu/pubs/18-kdd-xstream.pdf
- Idea: (i) **StreamHash** — sparse random projections computed by hashing feature *names* (strings), so the feature
  space may be unknown/evolving and categorical values can enter as string features ("field=value", +1);
  (ii) **Half-Space Chains** of depth D in the K-dim projected space, with bin counts stored in **count-min sketches**
  per level; score at level l = extrapolated bin-count 2^l·H_l[z]; chain score = min over levels; ensemble = mean over
  M chains (low = outlier). Windowed reference/current counts as in HS-Trees.
- Categorical: explicitly supported ("we do not assume anything about the types of features: they may be categorical
  or numerical"), via string feature names.
- Complexity: constant time and space per update (paper claim); project page: >1,000 point updates/s.
- Reported results [published, Table 5, Spam-SMS, MAP, ψ = 1%]: HS-Stream 0.480, LODA 0.090, RS-Hash 0.291,
  xStream 0.505, xStream-1K 0.522. On Spam-URL (2.4 M rows, 3.2 M features) xStream beat HS-Stream, which ran out of
  memory at ψ = 7 days on a 1 TB-RAM server.
- Relevance: medium. The only classic density method that natively treats categorical values as tokens. But it models
  density in a random projection of one-hot tokens; whether it captures *pairwise* co-occurrence rarity (the local
  anomalies) is unclear — not measured. In `pysad`, not installed.

### 1.4 LODA — Pevný, Machine Learning 2016
- Citation (verified): T. Pevný, "Loda: Lightweight on-line detector of anomalies", Machine Learning 102(2):275–304,
  DOI 10.1007/s10994-015-5521-0. https://mlanthology.org/mlj/2016/pevny2016mlj-loda/
- Idea: k sparse random 1-D projections w_i^T x, one histogram per projection; score f(x) = −(1/k) Σ_i log p̂_i(w_i^T x).
  Histograms can be updated online; handles missing variables; can explain which features deviate.
- Categorical: none natively (numeric projections).
- Reported results [published, abstract]: matches or beats state of the art on 36 UCI datasets in batch and online
  settings (per-dataset numbers not extracted here). Note xStream's Spam-SMS table reports LODA MAP 0.08–0.09.
- Relevance: low for categorical streams (1-D projections of one-hot codes blur combinations).

### 1.5 iForestASD — Ding & Fei, 2013
- Citation: Z. Ding, M. Fei, "An anomaly detection approach based on isolation forest algorithm for streaming data
  using sliding window", IFAC Proceedings Volumes 46(20):12–17, 2013 (3rd IFAC ICONS, Chengdu). Bibliographic record
  verified via DBLP/reference lists; **full text and reported numbers not verified** (no DOI/full text retrieved).
- Idea: sliding window of size w; score each window with the current Isolation Forest; if the anomaly rate in the
  window exceeds a threshold u (drift suspected), retrain a fresh IF on the latest window (description consistent
  with `pysad.models.IForestASD`).
- Categorical: same as IF (needs encoding).
- Relevance: this is essentially the project's **sliding-window / periodic-retraining baseline with an IF model**,
  which already exists (IF 0.21/0.20 AUPRC [project]). Nothing new to gain.

### 1.6 MemStream — Bhatia, Jain, Srivastava, Kawaguchi & Hooi, WWW 2022
- Citation (verified): "MemStream: Memory-Based Streaming Anomaly Detection", WWW '22, pp. 610–621, arXiv:2106.03837.
- Idea: denoising autoencoder trained on a small initial normal set; a FIFO **memory** of N encodings. Score of a new
  record = distance (ℓ1) to its K nearest memory encodings (γ-discounted average; γ = 0 in most experiments). If
  score < β the encoding is written into memory (replacing the oldest), else it is not — guards against memory
  poisoning. Theoretical bound on memory size vs drift.
- Categorical: one-hot (KDD99 → 121 dims) or binary encoding (CICIDS-DoS).
- Reported results [published, Table 2, AUC-ROC, avg over runs]: KDD99 0.980 (best baseline xStream 0.957), NSL 0.978
  (HS-Tree 0.845), UNSW 0.972 (MStream 0.860), CICIDS-DoS 0.938 (MStream 0.930); loses on Ionosphere/Cardio/Satimage-2.
  NSL-KDD AUC-PR 0.959 ± 0.002 in 55 s (DILOF 0.822, 260 s; MStream 0.510, 0.08 s).
- Relevance: conceptually very close to what this project already has: autoencoder + memory + "do not learn from
  high-score records" (= the drift gate's exclusion) + kNN in latent space. The project's own **latent kNN scorer got
  0.07/0.07 AUPRC** [project scoring ablation], so MemStream's scoring rule is unlikely to help on these data.
  Its β-gated memory write is a useful related-work anchor for the gate's "exclude high-surprisal records" rule.

### 1.7 Kitsune / KitNET — Mirsky, Doitshman, Elovici & Shabtai, NDSS 2018
- Citation (verified): "Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection", NDSS 2018,
  arXiv:1802.09089.
- Idea: numeric features from damped incremental statistics; a feature mapper clusters correlated features into
  groups of size ≤ m; an ensemble layer of small autoencoders (one per group) outputs RMSEs; an output autoencoder over
  the normalised RMSEs gives the final score; alert if RMSE > φβ. Train-mode grace periods, then execute-mode;
  online SGD, one pass.
- Categorical: none (packet statistics are numeric).
- Reported results [published, qualitative]: outperforms incremental GMM and pcStream2 in AUC and EER; better EER than
  batch GMM on AR, Fuzzing, Mirai, SSL R., SYN and active-wiretap attacks; runs on a Raspberry Pi 3B. (Per-attack AUC
  values are in figures; not transcribed.)
- Relevance: low. Network-traffic-specific; an online AE ensemble is a weaker cousin of the project's masked model.

### 1.8 Streaming count / sketch methods (Count-Min, MIDAS, MStream, AVF)
- **Count-Min Sketch** (verified): G. Cormode, S. Muthukrishnan, "An improved data stream summary: the count-min
  sketch and its applications", J. Algorithms 55(1):58–75, 2005. w×b counters, d hash rows; point query = min over rows;
  overestimates only, error ≤ εN with prob 1−δ.
- **MIDAS** (verified): Bhatia, Hooi, Yoon, Shin, Faloutsos, AAAI 2020, 34(04):3242–3249, arXiv:1911.04464.
  Two CMS per edge (total count s_uv, current-tick count a_uv); score = (a − s/t)²·t² / (s(t−1)) — a chi-squared test
  that the current-tick rate equals the historical mean rate. MIDAS-R: decay a by α each tick (α = 0.5) and also
  score source/destination nodes, take max. O(w) time and O(wb) memory per edge. [published] DARPA AUC: MIDAS 0.91,
  MIDAS-R 0.95, SedanSpot 0.64; runtime 0.13 s / 0.39 s vs 83.66 s.
  Detects **bursts** (micro-clusters), not one-off rare records.
- **MStream** (verified): Bhatia, Jain, Li, Kumar, Hooi, WWW '21, pp. 3371–3382, DOI 10.1145/3442381.3450023,
  arXiv:2009.08451. Multi-aspect (categorical + numeric) records; categorical values hashed into b buckets per feature
  (FeatureHash) and jointly (RecordHash); numeric: log(1+x), streaming min-max, bucketise. Record score = MIDAS-style
  chi-squared on the record bucket + Σ per-feature scores (per-feature scores give explanations). Decay α.
  O(wd) time, O(wbd) memory. [published, Table 3, AUC] MStream KDD 0.91, DoS 0.93, UNSW 0.86, DDoS 0.91;
  MStream-AE 0.96/0.94/0.90/0.93; I-Forest 0.81/0.73/0.84/0.56; RCF 0.63/0.83/0.45/0.63.
  Again a **burst / group** detector; single-record novelty is only captured through the per-feature terms.
- **AVF — Attribute Value Frequency** (verified bibliographic record): Koufakou, Ortiz, Georgiopoulos, Anagnostopoulos,
  Reynolds, "A Scalable and Efficient Outlier Detection Strategy for Categorical Data", ICTAI 2007, pp. 210–217,
  DOI 10.1109/ICTAI.2007.125. Score = mean over attributes of the frequency of the record's value; one pass, linear.
  Reported numbers not extracted (unverified). This is the single-field count model; the project's IF baseline already
  uses per-field frequency features.

### 1.9 Online clustering detectors
- **DenStream** (verified bibliographic record): F. Cao, M. Ester, W. Qian, A. Zhou, "Density-Based Clustering over an
  Evolving Data Stream with Noise", SIAM SDM 2006, pp. 328–339, DOI 10.1137/1.9781611972764.29. Maintains potential
  and outlier micro-clusters with fading weights; points far from all potential micro-clusters fall into outlier
  micro-clusters. Anomaly score = distance to / weight of nearest micro-cluster. Numeric distances only; reported
  numbers not transcribed (clustering quality, not AD AUPRC).
- Relevance: low. Distance-based on one-hot categorical data degenerates to Hamming distance; the project's latent-kNN
  scorer (a distance-to-normal method) already failed (0.07 AUPRC).

### 1.10 Libraries
- `river` (Montiel et al., "River: machine learning for streaming data in Python", JMLR 22(110), 2021; verified):
  `anomaly` module has HalfSpaceTrees, LODA, LocalOutlierFactor, OneClassSVM, GaussianScorer, filters; `sketch` has
  Counter, HeavyHitters, Histogram. Pure-Python per-record `learn_one/score_one` (slow for 90k records × 5 seeds but
  feasible, minutes).
- `pysad` (Yilmaz & Kozat, arXiv:2009.02572; verified): xStream, HS-Trees, LODA, RS-Hash, iForestASD, RRCF, kitNet,
  MemStream-like wrappers; current PyPI 0.3.4 (Python ≥ 3.10).
- `pyod`: batch detectors (not checked in detail).

---

## 2. What the project's data look like (read-only inspection)

Source: `src/controltower/data/payments.py`, `configs/{philadelphia,chicago}.yaml`, `configs/scenarios/linear_spread.yaml`,
`data/processed/*_seed0.npz` (inspection script output in `ad_pilot03_out.txt`).

| City | Records (all) | Categorical fields (cardinality) | Numeric |
|---|---|---|---|
| Philadelphia | 180,884 | fm 36, dept 10, char_ 18, sub_obj 193, vendor_name 3,598 (1,049 singletons), doc_ref_no_prefix 30, contract_number 1,939 (213 singletons) | transaction_amount (min-max over all data) |
| Chicago | 134,763 | department_name 10, vendor_name 2,101, contract_number 2,097 (capped at 2,000 + anomaly values), voucher_prefix 34, check_year 46, check_month 49 | amount |

Observations that matter for detector choice:
1. **Almost purely categorical, low-dimensional (6–7 fields + 1 amount).** Tree/projection density methods
   (HST, RRCF, LODA, IF) need an encoding; one-hot has 5.8k (Phil) / 4.3k (Chic) dimensions.
2. **The amount is min-max scaled over the whole table including the injected anomalies** (global anomalies get
   2–5× the 99.9th percentile). Normal 99.9th pct = 0.056 (Phil) / 0.104 (Chic); smallest global-anomaly amount =
   0.112 / 0.211. So amount alone separates global anomalies from almost all normal records; numeric detectors get
   an easy signal on globals. (Also a mild leak: scaling statistics use future/anomalous data — worth one line in the
   report's limitations if not already there.)
3. **Injection mechanism is count-detectable by construction.** Global anomalies carry a never-seen vendor and a
   never-seen value in a second field; local anomalies copy each field from a *different* department's record, so
   they consist of common values in unseen combinations. Measured at arrival time in the predict-then-learn stream
   (seed 0, counts from all earlier experiences, amount in 20 E1-quantile bins):

   | City | E | anomalies with ≥1 unseen single value | anomalies with ≥1 unseen field pair | normal records with ≥1 unseen value | normal with ≥1 unseen pair |
   |---|---|---|---|---|---|
   | Philadelphia | E5–E10 | 0.50–0.55 (= the globals) | **1.00** | 0.013–0.025 | 0.135–0.210 |
   | Chicago | E5–E10 | 0.50–0.60 | **1.00** | 0.002–0.011 | 0.33–0.37 |

   Every injected anomaly has at least one never-seen field pair; 13–37% of normal records do too, so the task is
   about *ranking* pair rarity, not a binary novelty test.

Elliptic: 165 continuous features, labels from a real process; illicit transactions are not density outliers
(all unsupervised methods ≈ or below chance 0.128 [project]). No streaming-AD method in the survey is expected to
change that; I did not pilot anything on Elliptic.

## 3. Installed libraries (`py -3.12 -m pip list`, read-only)
numpy 1.26.4, pandas 2.2.2, scikit-learn 1.4.2, scipy 1.13.0, torch 2.6.0, xgboost 3.4.1, pymupdf 2.2.
**Not installed: river, pyod, pysad.** Installing them is a dependency change (requirements/lockfile) the team would
have to approve; the count-based candidate below needs only numpy.

---

## 4. Informal pilot: a pairwise count scorer under predict-then-learn [pilot]

Purpose: check whether a trivially cheap streaming-native model is in the same league, before recommending it.
Not a protocol result: plain script, seeds 0–4 (contaminated), raw scores (no gate/feedback/canary), but same
`build_experiences(data, linear_spread, default_rng(seed))` stream, same per-experience AUPRC
(`average_precision_score`) and `alert_volume` (AV@80%) as the project, averaged over E5–E10 then over seeds.
Hyper-parameters were fixed once a priori (smoothing 0.5 single / 0.1 pairs, 20 amount bins from E1, decay 0.5) and
**not tuned**.

Model (fields + binned amount, K = 8 Phil / 7 Chic):
- count1 (AVF-like): s1(x) = Σ_f −log((c_f(x_f)+0.5)/(N+0.5·|V_f|))
- count2: s1 + Σ_{f<g} [−log((c_fg+0.1)/(c_f+0.1|V_g|)) − log((c_fg+0.1)/(c_g+0.1|V_f|))] (symmetric conditional
  surprisal over all field pairs; exact dict counts — a CMS would give the same up to collisions)
- count2_decay: pairwise part only, all counts multiplied by 0.5 after each experience (MStream-style decay).
- Learn = add all records of the experience to the counts after scoring (labels never used; anomalies included).

| Method | Phil AUPRC | Phil AV@80% | Chic AUPRC | Chic AV@80% | Cost |
|---|---|---|---|---|---|
| count1 (single-field, AVF-like) [pilot] | 0.10 ± 0.02 | 57.8% | 0.50 ± 0.01 | 35.2% | seconds |
| **count2 (singles + pairs)** [pilot] | **0.54 ± 0.03** | **1.3%** | **0.945 ± 0.01** | **0.29%** | ~10 s per 5 seeds per city, 1 core |
| count2_decay [pilot] | 0.50 ± 0.02 | 1.5% | 0.944 ± 0.01 | 0.29% | same |
| Ours (gate+feedback+canary) [project] | 0.62 | 1.1% | 0.79 | 0.9% | 16/13 min per run |
| Ours + EWC [project] | 0.72 | 0.6% | 0.89 | 0.3% | 23/19 min |
| Periodic retraining [project] | 0.76 | 0.4% | 0.94 | 0.3% | 30/24 min |
| JEL [project] | 0.78 | 0.4% | 0.94 | 0.3% | 73/59 min |
| Isolation Forest [project] | 0.21 | 17.6% | 0.20 | 19.6% | — |

Split by anomaly type (count2, seeds 0–4, AUPRC of one type vs normals) [pilot]: Philadelphia global 0.60, local 0.30
(median rank of local anomalies at the top 1.0%); Chicago global 0.98, local 0.86.

Reading:
- On **Chicago**, a ~30-line count model with zero training is on par with periodic retraining and JEL (0.945 vs
  0.94 AUPRC, 0.29% vs 0.3% AV) and above every continual variant. On **Philadelphia** it is below periodic
  retraining (0.54 vs 0.76) and below ours (0.62), roughly at FT+replay (0.56).
- Philadelphia's weakness is surprising on *globals* (0.60), which carry an unseen vendor and an extreme amount:
  the unweighted sum over 28 pairs is dominated by pairs involving vendor/contract, where 1,049 singleton vendors make
  many normal records look novel too. A per-pair standardisation or max-over-pairs aggregation is the obvious fix —
  **not tried**, deliberately, to avoid tuning on contaminated seeds.
- count1 vs count2 shows the signal is in **pairwise co-occurrence**, i.e. exactly how the local anomalies are made.
  This supports the report's existing caveat that the synthetic anomalies favour models of field co-occurrence and
  that the masked model's field surprisal is (in effect) a smoothed, learned version of the same conditional counts.
- Decay barely matters (drift in these city streams is mild in the count sense).

## 5. Judgement

Can a simpler streaming-native detector match or beat the neural system and periodic retraining on these
categorical streams?
- **Tree/projection/clustering detectors (HST, RRCF, LODA, iForestASD, DenStream, Kitsune): very unlikely.** They
  need numeric encodings of high-cardinality categoricals, model marginal density in axis-aligned or projected
  space, and the closest existing measurement (Isolation Forest on frequency features, 0.21/0.20) is far below.
  Their only easy win is the amount of global anomalies.
- **MemStream**: its components (AE + memory + β gate + kNN) already exist in the project; the latent-kNN scorer
  failed (0.07). Low expected value.
- **MIDAS/MStream as published**: built for *bursts* of similar records (chi-squared on current vs historical rate);
  the injected anomalies are isolated rare records spread over E5–E10, so the burst score is the wrong statistic.
  Their *counting machinery* (hash/CMS counts per field and field combination, decay) is, however, exactly the right
  inductive bias.
- **Pairwise count/sketch scorer: plausible on par on Chicago and weaker on Philadelphia** [pilot, not protocol],
  at ~1/100 000 of the compute (seconds vs 24–30 min per run) and with built-in reason codes (the pair that is
  unseen). Even if it does not win, it is an important *missing baseline*: a reader will ask whether a frequency
  table does as well as a neural network, and on Chicago the pilot says yes.

Costs: count scorer — numpy only, O(K²) dict/CMS updates per record, memory O(#distinct pairs) (≈ a few 10^5 entries)
or fixed with CMS; no GPU, no epochs, no replay buffer, no forgetting by construction (counts are a sufficient
statistic of all past data, i.e. it is the "JEL" of count models for free). HST via river — new dependency,
pure-Python per-record loop (~minutes per run), expected weak.

## 6. Two concrete candidates and how to evaluate them on the existing protocol

### Candidate A (recommended) — "Pairwise count sketch" scorer (AVF + MStream-style counting, per-pair surprisal)
- Model: per-field and per-field-pair counts (exact dicts or Count-Min with w = 4, b = 2^16), amount as 20 quantile
  bins fitted on E1; score = s1 + Σ pairs conditional surprisal (formula in §4); optional decay α per experience.
  Per-field/pair contributions → reason codes compatible with `metrics.reason_codes`.
- Integration: a new regime in `scripts/run_pipeline.py` alongside `iforest`/`xgboost` (predict E_e with counts from
  E_1..E_{e-1}, then add E_e), so AUPRC, recall@1%, AV@80% and the per-experience table come out identically. It can
  also be plugged in as the scorer *inside* the gate/feedback/canary loop (the gate would then just skip adding
  flagged records to the counts).
- Pre-registration (to avoid tuning on contaminated seeds): fix the formula and hyper-parameters above *before*
  running; report seeds 0–4 for comparability with the main table, and, if the team uses fresh seeds 5–9 for any
  confirmation run, include this baseline there too. One aggregation variant at most (sum vs max over pairs), declared
  as an ablation.
- Elliptic: singles + amount-like quantile bins of all 165 features gives 13.6k pairs; either restrict to the 93 local
  features' singles (AVF-style) or mark "not applicable" — expected near chance like every unsupervised method.
- Cost: implementation ~1–2 h; full run 5 seeds × 2 cities < 2 min on one core. Fits easily in the remaining window.
- Expected outcome (hypothesis from pilot): ≈ periodic retraining on Chicago, below it on Philadelphia. Either way
  the report gains an honest "how much does the neural model add over counting?" row.

### Candidate B — Half-Space Trees (canonical streaming AD baseline)
- Model: `river.anomaly.HalfSpaceTrees` (t = 25, depth 15, window ψ = 250 as in the paper; or a numpy
  re-implementation, ~80 lines, to avoid a dependency) on the same per-field frequency features + amount that the
  project's IF baseline uses (`scoring.frequency_features`, used by `stream_baselines.iforest_scores`), warm-started on E1, then predict-then-learn
  record by record (window swaps inside an experience are allowed because they use no labels).
- Evaluation: identical metrics/table via a new `hst` regime; 5 seeds × 2 cities (+ Elliptic on its 165 numeric
  features, where HST is natively applicable).
- Cost: dependency install (or ~2 h own implementation); runtime minutes per run with river's per-record Python loop.
- Expected outcome (hypothesis): IF-like (≈0.2 AUPRC on cities); value is reviewer-facing completeness ("we also
  compared a standard streaming detector"), not performance. Lower priority than A; drop if time is short.
- (xStream on "field=value" and "field×field=value" string tokens is the more interesting but costlier variant —
  future work.)

## 7. Caveats
- All pilot numbers are informal, single-script, contaminated seeds, raw scores; they must not be quoted as results.
- The good pilot performance of a pairwise counter is partly an artefact of how local anomalies are injected
  (cross-department copies of common values ⇒ unseen pairs). That cuts both ways: it is also why field surprisal works.
- Published numbers above come from different datasets/metrics (mostly AUC-ROC on network intrusion data) and are not
  comparable with this project's AUPRC.
