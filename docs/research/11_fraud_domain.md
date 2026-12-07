# 11 — Financial fraud domain review (Research Agent 11)

Scope: what fraud signals the city data could carry vs. what the model uses; what the literature says about
Elliptic (and whether "below chance" is expected); fraud-detection practice for streams (drift, delayed labels,
alert feedback, synthetic-anomaly evaluation); which fraud claims are legitimate; 1–2 feasible improvements.
Read-only. Helper scripts (read-only, all < 1 min) are in
`<scratchpad>\research\r11\` (`profile.py`, `q.py`, `ell.py`, `anomtypes.py`).

Labels used below: **[LIT]** = published result, verified from the paper text; **[PROJ]** = this project's
existing outputs, re-analysed by me; **[NEW-CHECK]** = a quick diagnostic I computed now (not part of the project's
results, not tuned, not a method proposal unless stated).

---

## 1. What the city data contain vs. what the model uses

### 1.1 Fields

| | Raw columns | Used by the model (`configs/*.yaml`) | Unused |
|---|---|---|---|
| Philadelphia FY2017 (238,894 rows, 16 cols) | fy, fm, check_date, document_no, dept, department_title, char_, character_title, sub_obj, sub_obj_title, vendor_name, doc_ref_no_prefix, doc_ref_no_prefix_definition, contract_number, contract_description, transaction_amount | categorical: fm, dept, char_, sub_obj, vendor_name, doc_ref_no_prefix, contract_number; numerical: transaction_amount | check_date (109 distinct dates), document_no (≈unique id), contract_description, the *_title duplicates |
| Chicago (192,175 rows, 6 cols) | voucher_number, amount, check_date, department_name, contract_number, vendor_name | department_name, vendor_name, contract_number (top-2000, rest `__OTHER__`), voucher_prefix (first 4 chars), check_year, check_month; amount | full voucher number, day of month |

Neither file contains anything that identifies *who* initiated/approved a payment, invoice numbers or invoice
dates, vendor master data (address, bank account, tax ID, creation date), PO/goods-receipt links (three-way match),
approval limits, or any fraud label. These are exactly the fields most accounts-payable fraud tests rely on
(fictitious vendor = vendor master anomalies; employee–vendor collusion = shared address/bank; split purchases =
approval limits; duplicate invoices = invoice number/date). They are **unavailable**.

### 1.2 How the benchmark uses (and discards) the structure — important for any fraud claim

From `src/controltower/data/payments.py`:

1. **No temporal order in the city streams.** `build_experiences` shuffles each department's records and cuts
   disjoint slices; an "experience" is a random sample of the department mix, not a time window. `check_date` is
   not used; `fm` (fiscal month) and Chicago `check_year`/`check_month` are just categorical fields, and every
   experience contains all months/years. Chicago mixes 2002–2026 (2025–26 ≈ 52 % of rows) in every experience.
   **Consequence:** velocity, recency, time-since-last-payment, end-of-period spikes, sequences of payments to a
   vendor — the bread and butter of transaction-fraud features (see §3) — cannot be exploited or evaluated in the
   current city benchmark. The city "drift" is the synthetic department-share schedule (Hemati et al. 2022 design),
   not a real temporal drift.
2. **Amount is nearly signal-free for normal records.** Min-max scaling over the whole table (max 99 M in
   Philadelphia, 426 M in Chicago) puts the **median normal amount at 0.0008 (Phil) / 0.0005 (Chicago)**; p99 0.008
   / 0.022 **[NEW-CHECK, `q.py`]**. Injected global anomalies sit at median 0.20 / 0.38; local anomalies are
   indistinguishable from normals in amount. Squared error on this field is tiny compared to categorical
   cross-entropy, so the model is essentially a **categorical co-occurrence (attribute-consistency) detector**.
   Amount-pattern fraud (inflation within a vendor's normal range, round amounts, just-below-threshold amounts)
   is invisible to it.
3. **The injected anomalies are "outliers by design".** Global = vendor renamed to `GLOBAL ANOMALY VENDOR i`
   (unseen value), one more field set to an unseen value, amount 2–5× the 99.9th percentile. Local = every
   non-department field copied from a record of a *different* department, independently per field — so a local
   anomaly typically has 5–6 mutually inconsistent fields. In ADBench's taxonomy (Han et al. 2022) the project's
   "local" anomalies are really **dependency anomalies** (they break the joint structure of the fields), not
   "local" in the LOF/neighbourhood sense; worth a footnote to avoid terminology confusion.

### 1.3 Fraud-relevant signals that *are* computable from the available fields

| Signal | Field(s) | Notes from the data **[NEW-CHECK, `profile.py`]** |
|---|---|---|
| Vendor–department / vendor–object-code / vendor–contract consistency | vendor_name, dept, sub_obj, contract_number | This is what field surprisal already captures. 15.7 % of Philadelphia vendors are paid by >1 department. |
| New / one-time vendors | vendor_name | 1,840 of 5,506 Philadelphia vendors have exactly one payment → "unseen vendor" is common among *legitimate* records (relevant to §1.4). |
| Amount relative to the vendor's / object code's history (log-amount z-score) | amount + vendor/sub_obj | Not modelled (global min-max). Available without new data. |
| Duplicate payments (same vendor, amount, date) | vendor, amount, check_date | 30 % of Philadelphia rows share vendor+amount+date with another row (Chicago 5.8 %): mostly legitimate batch / imprest payments, so a naive duplicate rule would drown analysts. Needs invoice numbers to be useful → effectively unavailable. |
| Round amounts / Benford first digit | amount | Phil: 4.4 % multiples of 100, first-digit shares 1:0.291, 2:0.204, 3:0.126 … (Benford 0.301, 0.176, 0.125) — population-level test only, not a per-record detector. |
| Temporal (weekend, period-end, velocity) | check_date | Philadelphia: 0 weekend payments, 109 dates in FY2017. Usable only if the stream were ordered by date (it is not, §1.2). |
| Split purchases below approval limits | amount + vendor + date | Needs the approval thresholds → **unavailable** (policy information). |
| Credit memos / negative amounts | amount | 1.2 % negative in Phil, 0.17 % in Chicago; legitimate reversals, not fraud by themselves. |

### 1.4 Per-anomaly-type breakdown of existing results **[PROJ, seed 0 only, `anomtypes.py`]**

Mean over E5–E10 of AUPRC computed separately for each injected type vs. normals, from the saved per-record scores
`results/final/scores/<city>_<method>_s0.npz` (seed 0 = contaminated by inspection; one seed, indicative only):

| Method | Phil global | Phil local | Chic global | Chic local |
|---|---|---|---|---|
| Ours (full) | 0.35 | 0.72 | 0.68 | 0.90 |
| Ours + EWC | 0.54 | 0.69 | 0.88 | 0.91 |
| EWC + replay | 0.45 | 0.60 | 0.83 | 0.92 |
| Periodic (quarterly) | 0.47 | 0.76 | 0.93 | 0.99 |
| JEL | 0.48 | 0.74 | 0.83 | 1.00 |
| Isolation Forest | 0.49 | **0.01** | 0.38 | **0.01** |
| XGBoost (delayed labels) | **0.83** | 0.28 | **0.83** | 0.42 |

Observations: (i) the surprisal model finds the *dependency-type* (local) anomalies better than the "obvious"
global ones — plausibly because legitimate one-time vendors (1.3 above) are just as surprising as the fake unseen
vendor, while the extreme amount adds almost nothing after min-max scaling (1.2); (ii) Isolation Forest only finds
the extreme-amount globals; (iii) XGBoost with delayed labels learns the global pattern (shared generator) but not
the local one (each local anomaly is a different combination). This is a mechanistic, domain-level explanation of
the headline numbers and costs no compute. It is a hypothesis for (i) — not tested.

---

## 2. Elliptic: what is known, and is "below chance" expected?

### 2.1 Published results **[LIT]**

- **Weber et al. 2019**, "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for
  Financial Forensics", KDD'19 Workshop on Anomaly Detection in Finance, arXiv:1908.02591
  (https://arxiv.org/abs/1908.02591). 203,769 transactions; 2 % (4,545) illicit, 21 % (42,019) licit; 72
  aggregated features built "one-hop backward/forward" from each node. Temporal split: steps 1–34 train, 35–49
  test. Illicit F1 (Table 1): **RF AF 0.788** (P 0.956, R 0.670), RF AF+NE 0.796, RF LF 0.694, LR AF 0.481, MLP AF
  0.653, GCN 0.628, Skip-GCN 0.705; Table 2: **EvolveGCN 0.720** vs GCN 0.705. Aggregated features help every model
  (AF > LF). Dark market (step 43): "this event causes all methods to perform poorly after the shutdown. Even a
  Random Forest model re-trained after every test time step, assuming the availability of ground truth after each
  time, is not able to reliably capture new illicit transactions after the dark market shutdown."
- **Pareja et al. 2020**, "EvolveGCN: Evolving Graph Convolutional Networks for Dynamic Graphs", AAAI 2020,
  arXiv:1902.10191 (https://arxiv.org/abs/1902.10191). On Elliptic (minority-class F1, figure only):
  EvolveGCN-O beats static GCN but not GCN-GRU; "All methods perform poorly starting at step 43 … Even dynamic
  models are not able to perform reliably, because the emerging event has not been learned."
- **Lorenz et al. 2020**, "Machine learning methods to detect money laundering in the Bitcoin blockchain in the
  presence of label scarcity", ICAIF '20, doi:10.1145/3383455.3422549 (arXiv:2005.14635). Same Elliptic split.
  Supervised: RF illicit F1 0.83, XGBoost 0.76, LR 0.45. **Unsupervised (Table 1, illicit F1 at contamination
  0.05/0.10/0.15/0.20):** LOF 0.11/0.15/0.19/0.18, ABOD 0.07, KNN 0.03–0.06, OCSVM 0.01–0.04, CBLOF 0.01–0.04,
  PCA 0.01–0.02, **IF 0.00–0.01**, vs RF 0.82/0.58/0.46/0.39 at the same alert rates. Their explanation (UMAP):
  "the illicit instances in the dataset are not actually outlying, but instead hiding among licit transactions";
  they also note that earlier positive AML anomaly-detection results "often use synthetically generated anomalous
  data points that are outliers by design". Their remedy: active learning — a few hundred labels approach the
  supervised RF.
- **Qiao et al. 2024**, "Generative Semi-supervised Graph Anomaly Detection" (GGAD), NeurIPS 2024,
  arXiv:2402.11887. Table 1, Elliptic, **unsupervised graph anomaly detectors using the edges**: AUROC DOMINANT
  0.296, AnomalyDAE 0.496, OCGNN 0.258, AEGIS 0.455, GAAN 0.259, TAM 0.404 — **all ≤ 0.5, i.e. at or below
  chance**; AUPRC 0.044–0.087. Even their semi-supervised GGAD (15 % known normal nodes) reaches AUROC 0.729 /
  AUPRC 0.243.
- **Tang et al. 2023**, "GADBench: Revisiting and Benchmarking Supervised Graph Anomaly Detection", NeurIPS 2023
  D&B, arXiv:2306.12251: in the supervised setting "tree ensembles with simple neighborhood aggregation can
  outperform the latest GNNs" (consistent with Weber's RF > GCN). (I did not verify its Elliptic numbers.)

### 2.2 Is the project's below-chance result expected? — **Yes.**

Project: field-surprisal AUPRC ≈ 0.08 vs chance 0.128; XGBoost with one-experience-delayed labels 0.80 **[PROJ]**.
Both halves match the literature: supervised tree ensembles work (Weber, Lorenz), unsupervised outlier scores do
not and are frequently *inverted* (GGAD AUROCs < 0.5, Lorenz IF F1 ≈ 0).

Quick check on this repo's data **[NEW-CHECK, `ell.py`; labelled rows of steps 6–49 pooled, features standardised
with steps 1–5 stats and clipped ±10 as in the adapter; illicit share 0.115]**:

| Score (higher = more anomalous) | AUROC | AUPRC |
|---|---|---|
| L2 norm of standardised features (all 165) | 0.257 | 0.072 |
| L2 norm, local features only | 0.149 | 0.064 |
| total degree (edges) | 0.385 | 0.100 |
| in-degree | 0.484 | 0.122 |
| distance of local features to neighbour mean (edges) | 0.264 | 0.073 |
| *negated* L2 norm (label-informed sign flip — **not** a legitimate unsupervised method) | 0.743 | 0.262 |

So on Elliptic, **illicit transactions are more *typical* than licit ones** — any "distance from the bulk"
detector (surprisal, reconstruction, IF, kNN) is pushed below chance. This reproduces Lorenz et al.'s qualitative
finding on our own preprocessing. Post-shutdown (steps ≥ 43) the illicit share among labelled rows drops to 2.5 %,
which also lowers per-experience AUPRC in E9–E10.

### 2.3 Would the unused edge list help an *unsupervised* detector? — **Unlikely.**

- The 72 aggregated features already encode one-hop neighbourhood statistics (Weber et al.), so the graph is
  partially "in" the features already.
- Published unsupervised GNN detectors that consume the edges are at/below chance on Elliptic (GGAD Table 1).
- Simple edge-derived scores on this data are at/below chance (degree AUROC 0.39–0.48; neighbour-deviation 0.26).
- The repo already has `edge_features` / `--with-edges` (`src/controltower/data/elliptic.py`,
  `scripts/run_elliptic.py`), never run on real data. Appending them to the surprisal model is cheap but I would
  expect no gain; if run, report it as a negative-control, not as a tuned attempt.
- Edges *do* help supervised/semi-supervised use: Weber AF+NE > AF for RF/LR/MLP; GGAD semi-supervised. Hence the
  edge list is a natural fit for the **label-using** arm (XGBoost-delayed or analyst-feedback), e.g. neighbour
  counts of *already-confirmed* illicit transactions — a label-propagation feature. That is future work unless the
  team wants a small extra baseline.

---

## 3. Fraud-detection practice relevant to continual / streaming settings

- **Dal Pozzolo et al. 2015**, "Credit card fraud detection and concept-drift adaptation with delayed supervised
  information", IJCNN 2015, doi:10.1109/IJCNN.2015.7280527; journal version **Dal Pozzolo, Boracchi, Caelen,
  Alippi, Bontempi 2018**, "Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy",
  IEEE TNNLS 29(8):3784–3797, doi:10.1109/TNNLS.2017.2736643 (verified via Crossref; text read from the authors'
  PDF). Key points, all directly relevant:
  - *Verification latency*: most transactions get labels only after days (they use δ = 7 days); latency "is
    harmful when concept drift occurs".
  - *Alert–feedback interaction*: investigators "can only check few alerts per day"; the recent labels are the
    feedback on alerts, which are "not representative" (high-score, different fraud prior) → **sample selection
    bias**. Their best strategy: train **separate** models on feedback and on delayed supervised samples, then
    aggregate.
  - *Metric*: alert precision P_k (share of frauds among the top-k alerts per day, k = 100 cards), not AUC.
  Mapping to the project: M4 (top-1 % alerts → simulated analyst → confirmed normals replayed and used for
  re-ranking) is exactly an alert–feedback loop, so its replayed "confirmed normals" are a **selection-biased**
  sample (normals that looked anomalous). That is a principled candidate explanation for "feedback hurts Chicago"
  (hypothesis, untested). The XGBoost-with-delayed-labels baseline is the delayed-supervised arm; the project's
  AV@80 % and top-1 % budget metrics are in the spirit of P_k (alert-budget metrics) — a good point to make in the
  report.
- **Han et al. 2022**, "ADBench: Anomaly Detection Benchmark", NeurIPS 2022 D&B, arXiv:2206.09426. (i) "none of the
  benchmarked unsupervised algorithms is statistically better than others"; (ii) "with merely 1% labeled
  anomalies, most semi-supervised methods can outperform the best unsupervised method"; (iii) on synthetic
  anomaly types (local, global, dependency, clustered) "the best unsupervised methods for specific types of
  anomalies are even better than semi- and fully-supervised methods" — performance "highly depends on the
  alignment of its assumptions and the underlying anomaly type". Directly explains §1.4: each detector wins on
  the injected type that matches its inductive bias (IF ↔ extreme amount; surprisal ↔ dependency breaks).
- **Liu et al. 2022**, "BOND: Benchmarking Unsupervised Outlier Node Detection on Static Attributed Graphs",
  NeurIPS 2022 D&B, arXiv:2206.10071: "many deep graph-based methods are good at detecting synthetic outliers but
  are useless in detecting organic outliers"; "there is a wide detection performance gap on synthetic vs. organic
  outliers, calling for more realistic outlier generation approaches".
- **Lorenz et al. 2020** (above): positive AML anomaly-detection results often rely on synthetic outliers "by
  design"; on real labels the approach fails.
- Related (not deeply read): Gu & Zou, "Three Revisits to Node-Level Graph Anomaly Detection", LoG 2023,
  arXiv:2403.04010 — proposes more diverse injection because existing benchmarking "exhibit[s] limitations".
- ACFE *Occupational Fraud 2024: A Report to the Nations*: billing schemes ≈ 22 % of cases, median loss $100k —
  **figures seen only in secondary summaries; treat as unverified**, cite only if the primary PDF is checked.

**Synthesis:** the project's pattern — strong on injected anomalies (cities), at/below chance on real illicit
labels (Elliptic), while a delayed-label supervised model is strong on Elliptic — is precisely the
synthetic-vs-organic gap documented by Lorenz 2020, BOND 2022 and GGAD 2024. It is an expected, publishable
negative result, not a bug.

---

## 4. Recommendations

### 4.1 Claims the project can legitimately make

Can claim:
- "Continual unsupervised detection of **injected attribute-inconsistency anomalies** (Hemati et al. 2022
  protocol) in municipal payment streams with a synthetic department-mix drift", with the measured AUPRC/AV.
- On Elliptic: "an unsupervised, distance/surprisal-based detector ranks real illicit transactions below chance;
  this agrees with Lorenz et al. (2020) and with unsupervised graph detectors in Qiao et al. (2024, AUROC ≤ 0.5),
  whereas a supervised model with one-experience-delayed labels reaches 0.80 AUPRC, consistent with Weber et al.
  (2019)." Plus the dark-market observation (all methods, including Weber's per-step-retrained RF, degrade after
  step 43).
- The alert-budget metrics (AV@80 %, recall@1 %) follow fraud-operations practice (alert precision under a fixed
  investigation capacity, Dal Pozzolo et al. 2018).

Should NOT claim:
- "Fraud detection" in the city data (no fraud labels; injected anomalies are outliers by design; no temporal
  order; amount effectively unused).
- That the city results transfer to real fraud, or that adding the Elliptic graph would fix the unsupervised
  result.
- That the city drift is real-world drift (it is a synthetic department-share schedule; records are shuffled).
- Use the term "local anomalies" without noting they are dependency-type anomalies in ADBench's taxonomy.

### 4.2 Candidate improvements (feasible in the window; all are hypotheses)

**R1 — Per-anomaly-type + "illicit are inliers" diagnostics (zero training, ~1 h incl. table).**
Add the §1.4 global/local breakdown (all 5 seeds; the scores are already saved in `results/final/scores/`) and the
§2.2 Elliptic AUROC < 0.5 diagnostic with the Lorenz/GGAD citations to the Results/Discussion. Justification: turns
two "known problems" (Elliptic below chance; modules add little) into explained, literature-anchored findings at
no compute cost, and it is honest (no new tuning). Caveat: seeds 0–4 are contaminated by inspection; present as
descriptive analysis, not as a test.

**R2 — Domain-realistic anomaly probe on saved models (inference only, ~half a day).**
Score a small held-out set of *fraud-like* perturbations with the saved final models
(`results/final/versions/*.pt`), no retraining: (a) **amount inflation within a consistent record** (copy a normal
record, multiply amount by 3–10× but keep it inside the city's normal range); (b) **new vendor, otherwise
consistent** (rename vendor only); (c) **exact duplicate** of a recent normal record. Report recall@1 % per probe
for ours, ours+EWC, periodic, IF. Expected (hypothesis): (a) and (c) near chance for the surprisal model because
amount is min-max-squashed and duplicates are perfectly typical; (b) partially detected but confounded by the
1,840 legitimate one-time vendors. Justification: quantifies the synthetic-vs-organic gap (BOND, Lorenz) on the
city data with real domain patterns, gives a concrete limitation statement, and motivates a future fix
(log-amount / per-vendor amount normalisation). Must be presented as a stress test on frozen models, not as a new
benchmark; a fix (log-scaling amount + re-running) would need a full grid and is **future work**.

Not recommended within the window: running `--with-edges` on Elliptic as an "improvement" (literature and §2.2
suggest no gain); re-ordering the city streams by `check_date` (changes the benchmark, needs the full grid).
