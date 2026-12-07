# 09 — Analyst feedback (M4) and human-in-the-loop: why the re-rank hurts Chicago

Research Agent 9. Read-only investigation. All "this project" numbers below were measured by read-only
scripts in `scratchpad/research/fb/` (a1–a5.py) on the saved final runs (`results/final/*.csv`,
`results/final/scores/*.npz`, `results/final/versions/*.pt`); no training was run. Seeds 0–4 are
contaminated by repeated inspection, so every counterfactual below is **exploratory**, not evidence.

---

## 0. TL;DR

1. **The whole Chicago loss comes from the re-rank, not from the feedback replay.** Pre-re-rank AUPRC of
   `chicago_full` (E5–E10, 5 seeds) is **0.888**; after the re-rank it is **0.789** (−0.10). The
   `raw_auprc` of the same runs is ≥ the `no_feedback` arm (0.869, seeds 0–2), so the replay of confirmed
   normals is at worst neutral.
2. **ε is mis-calibrated by construction.** ε is the 1 % quantile of distances between *random pairs*, but
   the test is `min` over ~300–560 confirmed normals, i.e. a union of hundreds of ε-balls. On Chicago
   **15–46 %** of all records of an experience are discounted (mean 1,910 records/experience; 34–46 % in
   E7–E10), on Philadelphia 3–14 %. The report's sentence "only near-duplicates of a dismissed alert are
   affected" (main.tex §M4) is false.
3. **Global anomalies are pulled into the confirmed-normal region by an embedding collapse.** The global
   anomalies' unseen vendor tokens have embedding norm **0.00** in every saved model (median), because
   Adam with L2 weight decay (1e-5) shrinks every embedding row that receives no data gradient towards 0
   (update ≈ lr·sign(w) per step). Vendors that are seen but not recent decay the same way (median
   seen-vendor norm 2.5 → 0.35 over E2→E10 on Chicago). Confirmed normals near global anomalies have
   small vendor norms (0.18–0.70 vs 2.1 for confirmed normals overall) and share only ~1.1–2.2 of 6
   categorical values with them. So "close in latent space" means "both have a vendor the model no
   longer/never represents", not "same kind of payment".
   Result: **130/300 (43 %) global** and 45/300 (15 %) local anomalies of Chicago E5–E10 were halved;
   **113 of the 274 global anomalies that were in the raw top-1 % were discounted.**
4. The intended effect is real: before re-ranking, 798 of 1,359 (59 %) false alerts in the raw top-1 %
   (Chicago E5–E10, 5 seeds) were within ε of a confirmed normal. Halving only those normals would give
   AUPRC **0.940** (oracle, uses labels — upper bound only). The mechanism fails on *collateral* damage.
5. Two cheap post-hoc guards remove the damage on the saved runs (exploratory): never discount a record
   that carries a value never seen in training ("novelty guard": Chicago 0.789 → **0.905**,
   Philadelphia 0.605 → **0.635**), or discount only when the record's top reason-code values exactly
   match a confirmed normal (P1, §5: Chicago **0.895**, Philadelphia **0.620**, vs raw 0.888 / 0.597;
   ~1 anomaly discounted in 30 Chicago seed-experiences). Gains of the novelty guard are inflated by the injection design
   (all global anomalies carry unseen values).

---

## 1. What the code does

`src/controltower/feedback.py`, called from `scripts/run_pipeline.py` lines 146–164:

1. Score `E_e` with the deployed model → `s` (field surprisal); log `raw_auprc`.
2. `fb.rerank`: embed `E_e` and the last ≤ 2,000 confirmed normals `N` with `model.latent` (32-d, no
   mask). `ε_e` = 1 % quantile of ‖z_a − z_b‖ over 2,000 random pairs of `E_e`.
   `s'(r) = s(r)·(1 − 0.5·1[min_n ‖z(r) − z(n)‖ ≤ ε_e])`.
3. All reported metrics (AUPRC, AV@80 %, R@1 %) are computed on `s'`.
4. `fb.review`: top 1 % of `s'` are alerts; the simulated analyst reads `labels` (ground truth); verdict-0
   alerts are appended to `N` (also replayed in training via `combine_hooks`).
5. `n_repeat_false_alerts` = false alerts in the top 1 % **of `s'`** that are near `N` — measured after
   the re-rank, so it is nearly 0 by construction (0.17/experience) and cannot show whether the mechanism
   works. The pre-re-rank figure (59 % of raw top-1 % false alerts are "near") is the meaningful one.

## 2. Diagnosis (this project's measurements)

Reconstruction: for each run and experience I loaded the version that scored it (last accepted version
before the commit of `E_e`), recomputed raw scores, and recovered the exact discount mask from the
saved final scores (`s'/s ∈ {1, 0.5}`; 100 % of records matched one of the two, and the reconstructed
analyst alerts equal the audit JSON's alert rows). Confirmed-normal sets reproduce the CSV counts.

### 2.1 Pre- vs post-re-rank AUPRC (E5–E10 means)

| run | seeds | raw AUPRC | after re-rank | oracle: discount only normals |
|---|---|---|---|---|
| chicago_full | 0–4 | 0.888 | 0.789 | 0.940 |
| chicago_full_ewc | 0–4 | 0.933 | 0.892 | – |
| chicago_no_feedback | 0–2 | 0.869 | 0.869 | – |
| chicago_fb_budget0005 / 002 | 0–2 | 0.896 / 0.904 | 0.789 / 0.810 | – |
| philadelphia_full | 0–4 (oracle: 0–2) | 0.602 | 0.617 | 0.710 |
| philadelphia_full_ewc | 0–4 | 0.715 | 0.720 | – |
| philadelphia_no_feedback | 0–2 | 0.590 | 0.590 | – |

The re-rank costs Chicago 0.04–0.11 in every configuration (budget 0.5 %, 1 %, 2 %, ± EWC), and is
roughly neutral to slightly positive on Philadelphia. (`chicago_full` per seed, raw → final: 0.94→0.83,
0.92→0.86, 0.95→0.78, 0.84→0.73, 0.79→0.75.)

### 2.2 How many anomalies were discounted (chicago_full, 5 seeds, E5–E10)

| record type | n | discounted (d ≤ ε) | in raw top-1 % | of those discounted |
|---|---|---|---|---|
| global anomaly | 300 | 130 (43 %) | 274 | 113 |
| local anomaly | 300 | 45 (15 %) | 289 | 38 |
| normal | 190,167 | 57,131 (30 %) | 1,359 | 798 |

Philadelphia (seeds 0–2): global 40/180 (22 %), local 19/180 (11 %), normals 10 %.
Seed 0 alone: global anomalies in the top 1 % fell from 60 (raw) to 49 (final).

Why a 0.5 discount is so costly: the injected anomalies sit at the very top of the raw ranking, but so do
~90 false alerts per experience; halving an anomaly's score moves it below hundreds of undiscounted
moderately-surprising normals, while AUPRC (and AV@80 %) is dominated by the few top positions.

### 2.3 Root cause A — ε calibrated for one pair, applied to a union of balls

Let `p = P(‖z_a − z_b‖ ≤ ε) = 0.01` for a random pair. The test asks whether *any* of `|N|` confirmed
normals is within ε. If the confirmed normals were independent random draws the coverage would be
`1 − (1 − p)^{|N|}` → 0.95 for |N| = 300. Coverage is lower because confirmed normals cluster, but still
large and **growing with |N|** (measured, Chicago, mean over 5 seeds):

| E | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|
| |N| | 94 | 188 | 280 | 353 | 423 | 469 | 504 | 536 |
| share of records discounted | 0.20 | 0.17 | 0.15 | 0.21 | 0.34 | 0.40 | 0.46 | 0.44 |

Chicago's later experiences are smaller (4.4–6.1 k records vs ~9 k) while |N| keeps growing, and its
latent space is tighter (ε 3.6–5.5 vs dense clusters), so coverage explodes; Philadelphia stays at 3–14 %.
"Near-duplicate" would require ε calibrated on the **nearest-confirmed-normal distance distribution**
(e.g. its 1 % quantile), not on random pairs.

### 2.4 Root cause B — latent-space geometry of novel values (embedding collapse)

- Every global anomaly has `vendor_name = "GLOBAL ANOMALY VENDOR i"` and one other field with a unique
  unseen value (`data/payments.py::inject_anomalies`); the vocabulary is built over all data
  (`encode`), so these rows exist in `nn.Embedding` from the start but receive no data gradient.
- `torch.optim.Adam(weight_decay=1e-5)` adds `1e-5·w` to the gradient; for an unused row that is the
  only gradient, and Adam's normalisation turns it into a step of ≈ lr = 1e-3 per coordinate per step
  towards 0 (≈ 1,000+ steps per experience). Measured: median embedding norm of the global anomalies'
  vendor token = **0.000** in every saved model; median norm over all seen vendors decays 2.55 (E2) →
  0.35 (E10) on Chicago, 2.66 → 0.13 on Philadelphia, because vendors absent from the current
  experience + replay shrink the same way.
- Consequently every record whose vendor is unseen or stale is encoded with a ~zero vendor vector, and
  these records cluster in `z`. Confirmed normals are exactly such records (a false alert is typically a
  rare/stale vendor), so the global anomalies fall inside their ε-balls. The nearest confirmed normal of a
  discounted global anomaly shares only 1.1–2.2 of 6 categorical values with it and has a small vendor
  norm (median 0.18–0.70).
- The *same* collapse is why surprisal ranks global anomalies high (the decoder cannot predict a
  zero-vector token), which is why they are both in the top 1 % and near false alerts.

Side finding for other agents: the collapse means "unseen value" and "value not seen recently" become
indistinguishable for the encoder; it also affects the gate's latent MMD and the diversity replay rule.
AdamW (decoupled decay) or sparse embedding updates would change this; untested.

## 3. Validity issues of the simulated analyst

1. **Oracle analyst.** Verdicts are the evaluation labels themselves: perfect accuracy, no fatigue, a
   one-experience delay, every alert reviewed. Real analysts mislabel and leave alerts unreviewed
   (Dal Pozzolo et al. 2018 stress that feedback is scarce, delayed and biased by the alerting system).
   Results are an upper bound on what feedback can do.
2. **No direct test-label leakage, but supervision is used.** A record's verdict is requested only after
   its own experience is scored and it is never re-scored, so no evaluation label of `E_e` influences the
   scores of `E_e`. However the system is no longer unsupervised: it consumes ≈ 1 % labels per experience
   (`labels_used_total`, ~470–560 normal labels by E10). The comparison table must state the label budget
   next to the unsupervised baselines (FT+replay, EWC+replay, periodic, JEL, IF) and next to XGBoost,
   which uses all delayed labels.
3. **Same label source for supervision and evaluation.** Labels are "injected = 1, everything else = 0".
   The analyst therefore can only ever confirm the absence of *our* synthetic pattern; any mechanism that
   learns "what confirmed normals look like" learns the complement of the injector. Combined with root
   cause B, the feedback partly learns an artefact of the injection (unseen tokens).
4. **Selection bias / feedback loop.** Confirmed normals are drawn only from the model's own top
   alerts (alert–feedback interaction, Dal Pozzolo et al. 2018; hidden feedback loops, Sculley et al.
   2015). They are not a random sample of normals, so they should not be used to estimate the normal
   region's extent (exactly what the ε-ball does).
5. **Asymmetric use of verdicts.** Fraud verdicts (≈17/experience) are discarded; only normals are used.
   Deep SAD and DevNet both use the labelled anomalies, which are the more informative labels.
6. **Circular diagnostic.** `n_repeat_false_alerts` is computed on post-re-rank alerts (see §1.5).
7. **Hyper-parameters (γ, ε quantile, budget) were set and inspected on seeds 0–4.**

How to account for it in evaluation (recommendations):
- Report `raw_auprc` (model only) and the post-feedback AUPRC side by side; both exist in the CSVs.
- Report labels used per method; add one *label-matched* supervised reference if time allows (e.g.
  XGBoost/LogReg trained only on the analyst-reviewed alerts so far — same labels the feedback saw).
- A noisy-analyst sensitivity (flip a fraction ρ ∈ {0.05, 0.1} of verdicts) is cheap if the re-rank is
  kept; it is future work otherwise.
- Never evaluate on records that were shown to the analyst (already true here; state it).

## 4. Literature (verified)

| work | verified via | relevance |
|---|---|---|
| Das, Wong, Dietterich, Fern, Emmott. *Incorporating Expert Feedback into Active Anomaly Discovery*. ICDM 2016, pp. 853–858, doi:10.1109/ICDM.2016.0102 | [OSU PDF](https://web.engr.oregonstate.edu/~afern/papers/icdm16-das.pdf), [researchr](https://researchr.org/publication/DasWDFE16/bibtex) | AAD: re-weights the components of an ensemble detector from analyst labels so that the top-B list holds more true anomalies. Feedback adjusts *weights of detectors/regions*, a smooth, global change, not a hard local veto. |
| Das, Wong, Fern, Dietterich, Siddiqui. *Incorporating Feedback into Tree-based Anomaly Detection*. KDD 2017 IDEA workshop; arXiv:1708.09441 | [arXiv](https://arxiv.org/abs/1708.09441) | Applies the feedback idea to Isolation Forest leaves to push false positives down the ranking. |
| Siddiqui, Fern, Dietterich, Wright, Theriault, Archer. *Feedback-Guided Anomaly Discovery via Online Optimization*. KDD 2018, pp. 2200–2209, doi:10.1145/3219819.3220083 | [OSU PDF](https://web.engr.oregonstate.edu/~afern/papers/kdd18-siddiqui.pdf), [bibtex](https://bibtex.github.io/KDD-2018-SiddiquiFDWTA.html) | Frames feedback as online convex optimisation over detector weights; simple and efficient. Closest principled alternative to our ad-hoc veto. |
| Das, Islam, Jayakodi, Doppa. *Active Anomaly Detection via Ensembles* (later: *Effectiveness of Tree-based Ensembles for Anomaly Discovery: Insights, Batch and Streaming Active Learning*, JAIR). arXiv:1901.08930 | [arXiv](https://arxiv.org/abs/1901.08930v1) | Batch and streaming active anomaly discovery; GLAD for generic ensembles; argues feedback should act through a well-chosen ensemble/feature space. |
| Ruff et al. *Deep Semi-Supervised Anomaly Detection* (Deep SAD). ICLR 2020; arXiv:1906.02694 | [arXiv](https://arxiv.org/abs/1906.02694v2), [ICLR](https://iclr.cc/virtual/2020/poster/1748) | Uses labelled normals *and* anomalies in the training loss (normals pulled to a centre, anomalies pushed away). Learning from labels, rather than a post-hoc veto. |
| Pang, Shen, van den Hengel. *Deep Anomaly Detection with Deviation Networks* (DevNet). KDD 2019, pp. 353–362, doi:10.1145/3292500.3330871; arXiv:1911.08623 | [arXiv](https://arxiv.org/abs/1911.08623), [dblp](https://dblp.org/rec/conf/kdd/PangSH19) | Learns anomaly scores end-to-end from a few labelled anomalies with a Gaussian-prior deviation loss. |
| Pang, van den Hengel, Shen, Cao. *Toward Deep Supervised Anomaly Detection: RL from Partially Labeled Anomaly Data* (DPLAN). KDD 2021, pp. 1298–1308, doi:10.1145/3447548.3467417 | [arXiv](https://arxiv.org/abs/2009.06847v1) | Partially labelled anomalies + unlabelled data; also aims to keep finding *unknown* anomaly types — the property our veto violates. |
| Dal Pozzolo, Boracchi, Caelen, Alippi, Bontempi. *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy*. IEEE TNNLS 29(8), 2018 | [accepted PDF](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf), [polimi](https://re.public.polimi.it/handle/11311/1044896) | Feedback on alerts and delayed labels must be learned separately and aggregated; feedback samples are biased by the alerting system. Already cited in main.tex. |
| Frénay, Verleysen. *Classification in the Presence of Label Noise: a Survey*. IEEE TNNLS 25(5):845–869, 2014, doi:10.1109/TNNLS.2013.2292894 | [UCLouvain](https://research.dial.uclouvain.be/handle/2078.5/254107) | Taxonomy of label noise (robust / cleansing / tolerant); justification for a noisy-analyst sensitivity. |
| Sculley et al. *Hidden Technical Debt in Machine Learning Systems*. NIPS 2015, pp. 2503–2511 | [proceedings PDF](https://proceedings.neurips.cc/paper/2015/file/86df7dcfd896fcaf2674f757a2463eba-Paper.pdf) | Names hidden feedback loops as a system risk (model influences its own future training data). |
| Burges. *From RankNet to LambdaRank to LambdaMART: An Overview*. MSR-TR-2010-82 | [MSR](https://www.microsoft.com/en-us/research/?p=159784) | Learning-to-rank background: if feedback is used, a pairwise ranking objective (fraud above dismissed normals) is the natural loss. |

Not verified, not used as evidence: specific reported numbers of any of these papers (I did not extract
tables).

Common lesson: published feedback methods change the score **through a learned, smooth re-weighting of
detectors/features or a training loss that also uses the anomaly labels**; none uses a hard
"near any dismissed alert ⇒ halve" veto in an unsupervised embedding, which by design can suppress an
unseen anomaly type whenever it shares the embedding region of a dismissed alert.

## 5. Proposals

### P1 (recommended if M4 is kept): reason-code-matched dismissal

Idea: an analyst's "normal" verdict vouches for *the values that made the alert surprising*, nothing
else. Let `R_k(r)` be the k = 3 categorical fields with the largest surprisal of `r` (already computed as
reason codes), and `C` the confirmed normals. Define

```
match(r) = 1[ ∃ n ∈ C : x_j(r) = x_j(n)  ∀ j ∈ R_k(r) ]
s'(r)    = s(r) · (1 − γ · match(r))
```

Properties: (i) a value never seen before cannot be in any confirmed normal, so a record whose surprise
comes from a new value is **never** discounted (safety by construction, independent of embedding
geometry and of ε); (ii) no ε to calibrate; (iii) explanation-compatible: the alert UI can say "same
vendor/contract/voucher combination dismissed on <date>"; (iv) O(|C|) hash lookups.
Residual risk: a local anomaly whose three most surprising values coincide with a dismissed normal's —
this is a genuine repeat and arguably the analyst's call.

Exploratory counterfactual on saved runs (no retraining; seeds contaminated): see §5.3. P1 is ≥ raw
on every seed (Chicago per seed 0.945/0.941/0.953/0.843/0.790 vs raw 0.940/0.915/0.953/0.841/0.790;
Philadelphia 0.631/0.624/0.605 vs 0.595/0.608/0.587) and discounts one local anomaly in 30
seed-experiences on Chicago (≈ 0.03 per experience). Unlike P2b it does not rely on the novelty guard,
so it is less tied to the injector, but its gain over raw is small (+0.007 Chicago, +0.02 Philadelphia).

Falsification (pre-register before running on fresh seeds 5–9, or at least report as such):
- F1: any injected **global** anomaly is discounted → P1 is wrong (should be 0 by construction; a
  non-zero count means a bug).
- F2: post-re-rank AUPRC < raw AUPRC − 0.01 on Chicago or Philadelphia (mean over seeds) → the
  re-rank still hurts; remove it.
- F3: share of raw-top-1 % false alerts removed < 10 % → the mechanism does nothing useful; remove it
  (keep the simpler system).

### P2: novelty-guarded, coverage-calibrated ε-ball (minimal change to current code)

```
ν(r)   = 1[ ∃ j : x_j(r) ∉ V_j(E_1..E_{e−1}) ]          # carries a value never trained on
d(r)   = min_{n∈C} ‖z(r) − z(n)‖
ε_e    = Q_q { d(r) : r ∈ E_e },  q = 0.01             # calibrate on the quantity actually tested
s'(r)  = s(r) · (1 − γ · 1[d(r) ≤ ε_e] · (1 − ν(r)))
```

The novelty guard alone (keeping the old ε) is what recovers most AUPRC on the saved runs; the coverage
calibration bounds the number of discounted records to q·|E_e| by construction (fixes root cause A).
Weakness: the guard is close to an oracle for *this* injector (55 % of Chicago anomalies, all global
ones, carry a novel value), so its gain overstates real-world value; it does nothing for local
anomalies that fall near dismissed alerts. Falsification: as F2/F3, plus F4: discounted share of
records > 2 q (calibration broken).

### 5.3 Exploratory counterfactuals (this project, saved final runs, E5–E10 mean AUPRC)

Each variant re-applies a 0.5 discount to the **raw** scores of the same models; the training trajectory
would change in a real run (different alerts → different confirmed normals and replay), so these are
indicative only.

| variant | Chicago (s0–4) | records discounted / exp. | anomalies discounted / exp. | Philadelphia (s0–2) |
|---|---|---|---|---|
| raw (no re-rank) | 0.888 | 0 | 0 | 0.597 |
| current re-rank | 0.789 | ~1,900 | ~5.8 | 0.605 |
| exact match on all categorical fields | 0.888 | 30 | 0 | 0.603 |
| P2a: ε = 1 % of d(r) + novelty guard | 0.890 | 64 | 0 | 0.606 |
| P2b: original ε + novelty guard | 0.905 | 1,884 | 1.2 | 0.635 |
| **P1: reason-code match (k = 3, categorical fields)** | **0.895** | 405 | 0.03 | **0.620** |
| P1 ∧ original ε-ball | 0.894 | 209 | 0.03 | 0.620 |
| oracle (discount only true normals near) | 0.940 | – | 0 | 0.710 |

### Recommendation

Given ~6 days and that the re-rank is the only demonstrated harm in the system:

1. **Report-level fix (no runs needed):** say plainly that the re-rank, not the feedback replay,
   causes the Chicago drop; give the raw-vs-final numbers (0.888 → 0.789), the coverage numbers
   (15–46 % of records discounted, not "near-duplicates"), and the embedding-collapse mechanism. Correct
   the "only near-duplicates" sentence in §M4. This turns a negative result into an understood one.
2. **Code-level, if one run slot is available:** replace the ε-ball with P1 (or P2), or switch the
   re-rank off (`gamma: 0`) while keeping confirmed-normal replay, and re-run `full` on Chicago and
   Philadelphia (≈ 1–1.5 h for 5 seeds × 2 cities with 4 parallel runs). Pre-register F1–F3. If no slot
   is available, report the re-rank as a failed component and recommend removal; do not ship the
   current rule in the dashboard demo, since in a real deployment it would systematically hide
   new-vendor fraud behind dismissed new-vendor alerts.

## 6. Files

- Scripts (read-only analysis): `<scratchpad>\research\fb\a1.py`
  (CSV summary), `a2.py`/`a3.py` (mask reconstruction and geometry), `a4.py`/`a5.py` (counterfactuals).
- Outputs: `...\research\fb\geo_*.csv`, `cf_*.csv`, `cf5_*.csv`.
