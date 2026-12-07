# 13 — Literature and state of the art (Research Agent 13)

Scope: (1) verify `report/references.bib` and `docs/literature/novelty_check.md`; (2) cross-cutting SOTA review
(tabular AD benchmarks, deep vs shallow, continual AD, streaming AD, retraining vs CL, fraud under drift);
(3) method cards; (4) the three findings that most change the project's claims.

Verification method: web search / fetch of arXiv, publisher, proceedings, DBLP, Crossref pages (Dec 2026).
"Verified" = title, authors, year and venue confirmed on at least one primary or bibliographic source.
Statements of published results are quoted or paraphrased from abstracts/READMEs that were actually fetched;
nothing here is a result of this project unless explicitly labelled "project".

---

## 1. Bibliography check (`report/references.bib`, 19 entries)

| Key | Status | Issues / suggested fix |
|---|---|---|
| hemati2022continual | Verified (arXiv 2112.13215; AAAI-22 Workshop on AI in Financial Services: Adaptiveness, Resilience & Governance) | OK. Optional: full workshop name. |
| schreyer2022federated | Verified (arXiv 2210.15051) | **Missing venue**: presented at NeurIPS 2022 Workshop "Federated Learning: Recent Advances and New Challenges" (neurips.cc/virtual/2022/58162). Add `howpublished`. |
| schreyer2017detection | Verified (arXiv 1709.05254; v2 Aug 2018) | OK. Note v1 and v2 abstracts report different metrics; cite v2 if quoting numbers. |
| kirkpatrick2017overcoming | Verified (PNAS 114(13):3521–3526, DOI 10.1073/pnas.1611835114) | OK. |
| rolnick2019experience | Verified (NeurIPS 2019, NeurIPS 32) | Bib OK. **Content caveat**: the paper's CLEAR method is for multi-task *reinforcement learning*; cite it only as "experience replay reduces forgetting", not as evidence for tabular/AD replay. |
| lomonaco2021avalanche | Verified (CVPRW 2021, CLVision) | OK ("and others" acceptable). CVF bibtex pages 3600–3610. |
| pezze2022continual | Verified (arXiv 2212.11192, Dalle Pezze, Anello, Masiero, Susto; v2 Sep 2024) | OK. It is image/pixel-level AD on MVTec (SCALE, compressed replay) – the novelty table's "images" description is correct. |
| gorishniy2021revisiting | Verified (NeurIPS 2021) | OK. |
| thimonier2024beyond | Verified (ICML 2024, PMLR 235:48097–48123) | OK; could add PMLR volume/pages. |
| liu2008isolation | Verified (ICDM 2008, pp. 413–422, DOI 10.1109/ICDM.2008.17) | OK. |
| chen2016xgboost | Verified (KDD 2016, DOI 10.1145/2939672.2939785) | Page range 785–794 not shown on fetched pages (widely cited as such); low risk. |
| bifet2007adwin | Verified (SDM 2007, pp. 443–448, DOI 10.1137/1.9781611972771.42) | OK. |
| gama2014survey | Verified (ACM CSUR 46(4), art. 44, DOI 10.1145/2523813) | OK. |
| dalpozzolo2018credit | Verified (IEEE TNNLS 29(8), 2018, DOI 10.1109/TNNLS.2017.2736643) | Pages 3784–3797 not confirmed on fetched pages; low risk. |
| weber2019elliptic | Verified (arXiv 1908.02591; KDD'19 Workshop on Anomaly Detection in Finance) | OK. |
| altman2023realistic | Verified (NeurIPS 2023 Datasets & Benchmarks, 6 authors as listed) | OK. |
| mitchell2019model | Verified (FAT* 2019, DOI 10.1145/3287560.3287596) | Pages 220–229 not shown on fetched pages; low risk. |
| acfe2020 | Verified (ACFE 2020 Report to the Nations) | OK. |
| osfi2025e23 | Verified on OSFI's own letter page: dated **September 11, 2025**, effective **May 1, 2027** | OK. |
| gretton2012kernel | Verified (JMLR 13(25):723–773) | OK. |

**No fabricated or wrong entries found.** Errors: one missing venue (schreyer2022federated); one relevance
caveat (rolnick2019 is RL). The header comment "19 entries = 17 papers + 2 reports" is consistent.

### `docs/literature/novelty_check.md`

| Claim / source | Status |
|---|---|
| Hemati 2022, Schreyer 2022, Dalle Pezze 2022, Thimonier 2024, Dal Pozzolo 2018 | Verified (above). |
| ROSFD 2025 (arXiv 2504.10229) | Verified: **single author Vivek Yelleti**, arXiv preprint (not peer reviewed); DDM/EDDM/ADWIN, ADWIN best; retrains only on detected drift. Table description accurate; add "preprint". |
| Continual graph learning for AML review (arXiv 2503.24259) | Verified: Deprez, Wei, Verbeke, Baesens, Mets, Verdonck 2025. Full text does discuss the Elliptic step-43 dark-market closure ("caused all methods to perform poorly") and notes the *joint* model may suffer from it. Accurate. |
| "Label-free drift signals miss step 43" (arXiv 2610.16534) | Verified in full text: Szandała & Raczkowski, Oct 2026 preprint: "No label-free channel forewarns or co-fires with the shutdown". Accurate; note it is a preprint about GNN explanation-drift monitors, not MMD/ADWIN. |
| DFRWS USA 2026 Elliptic leakage paper | Verified via dfrws.org listing (Šafář, Pluskal, Veselý, Ryšavý): reverse-engineers Elliptic feature semantics, argues leakage compromises Elliptic evaluations, proposes leakage-free temporal/graph split. PDF itself returned 403. |
| Preprint "Oct 2026, preprints.org 202610.1810" (analyst budget explore/exploit) | **Unverified** (403 and not found by search). Do not cite in the report unless the authors/title are confirmed. |
| arXiv 2501.12723 (listed in Sources only) | Verified: Mashiko et al. 2025, federated (non-model-sharing) AE for double-entry bookkeeping; preprint. Not discussed in the table – either add a row or drop it. |

---

## 2. State-of-the-art review: method / evidence cards

Legend: **[V]** verified on a primary/bibliographic page; **[P]** verified but preprint (not peer reviewed);
"Reported" = what the authors report, not reproduced here.

### A. Tabular AD benchmarks and "deep vs shallow"

1. **ADBench** — Han, Hu, Huang, Jiang, Zhao. NeurIPS 2022 Datasets & Benchmarks. [V] arXiv 2206.09426.
   - Core: 30 algorithms × 57 datasets; varies supervision, anomaly type (local/global/dependency/cluster), noise.
   - Reported (README, verbatim): "none of the benchmarked unsupervised algorithms is statistically better than
     others"; "with merely 1% labeled anomalies, most semi-supervised methods can outperform the best unsupervised
     method"; best unsupervised methods for a *specific* anomaly type can beat semi/fully supervised ones.
   - Limitations: mostly numeric, static (no drift, no stream); public datasets.
   - Relevance: high. The project's anomalies are *injected by type* (global/local) — exactly ADBench's controlled
     setting, where a type-matched detector wins; also implies the injector shapes the ranking.
2. **Bouman, Bukhsh, Heskes — "Unsupervised AD algorithms on real-world data: how many do we need?"** JMLR 25(105), 2024. [V]
   - 33 unsupervised algorithms × 52 real tabular datasets. Reported: EIF "significantly outperforms the most other
     algorithms"; kNN best on "local" datasets, EIF best on "global" datasets; "a toolbox with these two ...
     suffices". Abstract does not claim a deep method in the top tier.
   - Compute: both CPU-cheap. Relevance: high — the obvious cheap baselines (kNN on a one-hot/target-encoded or
     embedding space, EIF) for the project's local/global injection design.
3. **Campos et al. 2016 — evaluation of unsupervised outlier detection.** DMKD 30(4):891–927. [V] DOI 10.1007/s10618-015-0444-8.
   - kNN-family comparison; warns that the suitability of labelled datasets for outlier evaluation is "typically
     unknown"; proposes adjusted measures. Relevance: methodological backing for caution about *synthetic injected*
     anomalies and metric choice (AUPRC vs ROC).
4. **Ruff et al. 2021 — "A Unifying Review of Deep and Shallow Anomaly Detection."** Proc. IEEE 109(5):756–795. [V]
   - Unifies deep and shallow AD; empirical comparison with explainability. Relevance: framing reference for
     why the project should keep shallow baselines.
5. **Grinsztajn, Oyallon, Varoquaux 2022 — "Why do tree-based models still outperform deep learning on typical tabular data?"** NeurIPS 2022 D&B. [V]
   - Reported: tree-based models remain SOTA on medium-sized (~10K) tabular data; NNs struggle with uninformative
     features and irregular functions. Supervised, not AD. Relevance: explains XGBoost's Elliptic 0.80 (project).
6. **Shwartz-Ziv & Armon 2022 — "Tabular data: Deep learning is not all you need."** Information Fusion 81. [V]
   - Reported (v1): XGBoost beat TabNet/NODE/DNF-Net/1D-CNN with less tuning; ensemble deep+XGBoost best. Supervised.
7. **Gorishniy et al. 2021 (already in bib)** — no deep model universally beats GBDT. [V]

### B. Deep tabular AD close to the project's M1 (masked-feature modelling)

8. **MCM: Masked Cell Modeling for AD in Tabular Data** — Yin, Qiao, Zhou, Wang, Yang. ICLR 2024. [V]
   - Core: learnable multiple masks + diversity loss; score = reconstruction error averaged over masks.
   - Reported: SOTA on ODDS/ADBench; per-feature interpretability. Compute: light MLP, CPU-feasible.
   - Relevance: **very high, missing from the bib** — it is the closest published analogue of M1 (masked-feature
     prediction for tabular AD) and must be cited to position the novelty correctly ("masked modelling for tabular
     AD" is not new; the project's twist is categorical surprisal + CL).
9. **NPT-AD (Thimonier et al. ICML 2024, in bib)** — masked reconstruction with sample–sample attention; reported
   +2.4% F1, +1.2% AUROC over SOTA on 31 datasets. [V] Compute: transformer over the dataset; heavy for 90k rows on CPU.
10. **Shenkar & Wolf 2022 — internal contrastive learning for tabular AD.** ICLR 2022. [V]
    - Mutual information between a sample and its masked-out parts; another masked/self-supervised tabular AD method.
11. **DTE — Livernoche, Jain, Hezaveh, Ravanbakhsh, "On Diffusion Modeling for AD."** ICLR 2024. [V]
    - Diffusion-time estimation; its non-parametric approximation yields a ranking identical to kNN AD; evaluated on
      ADBench. Relevance: theoretical support that kNN is a principled strong baseline.

### C. Categorical-data AD (the project's data are mostly categorical)

12. **AVF — Koufakou, Ortiz, Georgiopoulos, Anagnostopoulos, Reynolds 2007**, "A Scalable and Efficient Outlier
    Detection Strategy for Categorical Data", ICTAI 2007. [V] (venue listing slightly inconsistent across UCF pages).
    - Formulation: score(x) = (1/m) Σ_j freq(x_j); low average attribute-value frequency ⇒ outlier.
    - Reported: single scan, linear in rows × attributes, as effective as slower competitors.
    - Relevance: **very high**. The project's "field surprisal" Σ_j −log p(x_j | x_−j) is a *learned conditional*
      generalisation of AVF (AVF ≈ marginal −log-frequency). A marginal-frequency (AVF / Σ −log p̂(x_j)) baseline
      and a pairwise-frequency baseline cost seconds on CPU and directly test whether the neural model adds value.
      With "global = unseen value combinations" injection, a pairwise co-occurrence count baseline may be very strong
      (hypothesis, not measured).
13. **CompreX — Akoglu, Tong, Vreeken, Faloutsos**, CIKM 2012, pp. 415–424, DOI 10.1145/2396761.2396816. [V]
    - Compression (MDL) dictionaries of normal patterns; anomaly = high code length. Parameter-free, linear time.
    - Relevance: code length = surprisal; principled categorical baseline, and naturally incremental.
14. **Taha & Hadi 2019 — "Anomaly Detection Methods for Categorical Data: A Review."** ACM CSUR 52(2), DOI 10.1145/3312739. [V]
    - 36 methods in 12 categories. Relevance: citation for the categorical-AD baseline family.
15. **EIF — Hariri, Carrasco Kind, Brunner**, IEEE TKDE 33(4):1479–1489, 2021. [V]; **ECOD — Li, Zhao, Hu, Botta,
    Ionescu, Chen**, IEEE TKDE 35(12):12181–12193 (online 2022). [V]
    - Cheap shallow baselines (PyOD). ECOD: per-feature empirical-CDF tail probabilities, parameter-free — on
      categorical data it essentially becomes a marginal-rarity score (close to AVF).

### D. Continual anomaly detection

16. **Faber, Corizzo, Sniezynski, Japkowicz — "Lifelong Continual Learning for AD: New Challenges, Perspectives,
    and Insights."** IEEE Access 12:41364–41380, 2024, DOI 10.1109/ACCESS.2024.3377690. [V]
    - Defines lifelong AD settings and a scenario generator; runs popular AD methods on lifelong scenarios.
      Follow-up framework pyCLAD. Relevance: the peer-reviewed reference for "continual AD" in tabular/non-image data;
      should replace/augment Dalle Pezze (image-only) in the report.
17. **Faber, Kanan, Lomonaco, Corizzo — "Continual Anomaly Detection: A Comprehensive Survey and Research Roadmap."**
    Preprints.org, Jan 2026, DOI 10.20944/preprints202601.1931.v1. [P] Full text not accessible (403).
18. **Faber, Smendowski, Corizzo — "Towards Principled Continual AD: A Systematic Framework and Benchmark Scenarios."**
    arXiv 2607.18289, Jun 2026. [P] Tabular CAD scenario construction on 3 cybersecurity datasets; abstract reports no
    method comparison.
19. **Lebichot et al. 2024 — "Assessment of catastrophic forgetting in continual credit card fraud detection."**
    Expert Systems with Applications, DOI 10.1016/j.eswa.2024.123445. [V metadata; findings only partly verified]
    - Worldline e-commerce data; 6 strategies, 13 methods; accuracy vs forgetting ("plasticity/stability
      visualization matrix"); delayed feedback. A secondary source (Deprez et al. 2025) says it compares replay and
      EWC to fine-tuning with autoencoders. Exact conclusions **not verified** (full text not readable).
    - Relevance: the closest *peer-reviewed* CL+fraud+AE study; must be cited in Related Work.

### E. Retraining vs continual learning / simple baselines

20. **GDumb — Prabhu, Torr, Dokania**, ECCV 2020, LNCS 12347:524–540. [V]
    - Greedy memory + retrain from scratch on memory at test time; reported to outperform CL methods in the
      formulations they were designed for, "rais[ing] concerns regarding our progress in CL".
21. **Prabhu et al. — "Computationally Budgeted Continual Learning: What Does Matter?"** CVPR 2023, pp. 3698–3707. [V]
    - Under a fixed per-step compute budget, traditional CL methods (distillation, sampling strategies, partial FT)
      did not beat a minimal baseline sampling uniformly from memory. GPU-scale vision; directional evidence only.
22. **Wild-Time — Yao et al.**, NeurIPS 2022 D&B. [V]
    - Real temporal shift benchmark; reported ~20% ID→OOD drop and "no ... continual learning ... method is
      consistently more robust to temporal shift than ERM".
23. **Ash & Adams — "On Warm-Starting Neural Network Training."** NeurIPS 2020 (33:3884–3894). [V]
    - Warm-started nets generalise worse than fresh initialisation at similar training loss; shrink-and-perturb
      closes the gap. Relevance: a mechanism for why the project's fine-tuned model (ours, FT+replay) trails fresh
      periodic retraining/JEL; shrink-perturb is a cheap, testable hypothesis (future work unless run).
24. **De Lange et al. — "A Continual Learning Survey: Defying Forgetting in Classification Tasks."** IEEE TPAMI
    (DOI 10.1109/TPAMI.2021.3057446). [V metadata] Joint training is the standard upper-bound reference in CL
    (stated in secondary sources, e.g. arXiv 2502.12388; survey wording itself not fetched).
25. **Verwimp et al. — "Continual Learning: Applications and the Road Forward."** TMLR 2024. [V metadata]
    Lists "faster (re-)training" as a CL application, i.e. CL justified by compute savings, not accuracy.

### F. Streaming AD and fraud under drift

26. **Cao, Ma, Zhu, Ting — "Revisiting streaming AD: benchmark and evaluation."** Artificial Intelligence Review 58(1),
    art. 8, 2024, DOI 10.1007/s10462-024-10995-w. [V via Crossref]
    - 9 streaming detectors vs 4 static detectors adapted to streams, 76 synthesized datasets (SCAR generator with
      sudden/gradual/incremental drift and global/local anomalies). Note: the arXiv id 2405.00704 that search engines
      attach to it resolves to an unrelated ChatGPT survey — **do not cite that arXiv id**.
27. **Parrino, Ajenjo, Remy, Stephan, Senellart, Boniol — "In a Streaming World, Should You Stand Still?"**
    KDD 2026 (arXiv 2609.39215, DOI 10.1145/3770855.3817495). [V metadata]
    - Reported: "contrary to common assumptions", static (never-updated) time-series AD methods "significantly
      outperform streaming approaches in most streaming settings". Time series, not tabular records.
28. **MemStream — Bhatia, Jain, Srivastava, Kawaguchi, Hooi**, WWW 2022. [V]
    - Denoising AE + FIFO memory of normal encodings; score = distance to memory; mechanisms to keep anomalies out
      of memory; theoretical memory-size bound for drift. Relevance: close analogue of M3's "exclude high-surprisal
      records from training" and of M4's "distance to confirmed normals" re-ranking.
29. **ROSFD — Yelleti 2025** [P] (see novelty check) — ADWIN-triggered retraining cuts retrains without hurting AUC.
30. **Dal Pozzolo et al. 2018 (in bib)** [V]; **Lebichot et al. 2021, "Incremental learning strategies for credit
    cards fraud detection"**, IJDSA 12(2):165–174. [V] — industrial fraud-under-drift with delayed labels; argue
    incremental learning as alternative to batch retraining (GDPR/data-retention motivation).

### G. Elliptic-specific caveats
- Weber et al. 2019 [V]: Random Forest beat GCN on Elliptic.
- Šafář et al., DFRWS USA 2026 [V listing]: feature semantics recovered; leakage in common Elliptic evaluations.
- Szandała & Raczkowski 2026 [P]: no tested label-free channel forewarns the step-43 shutdown.
- Unverified (secondary mention only): a 2026 paper reporting that under leakage-free evaluation traditional ML beats
  GNNs on Elliptic (huggingface.co/papers/2604.19514) — not checked, do not cite.

---

## 3. Three findings that most change what the project should claim or do

**F1. Joint/full retraining is the expected ceiling, and simple retrain/replay baselines routinely beat CL methods.**
GDumb (ECCV 2020), budgeted CL (CVPR 2023), Wild-Time (NeurIPS 2022: no CL method consistently beats ERM),
warm-starting (NeurIPS 2020: fine-tuned nets generalise worse than fresh ones) and the CL survey convention (joint =
upper bound) all predict the project's own result (project: JEL 0.78/0.94 and periodic 0.76/0.94 > ours 0.62/0.79).
→ The report should state this as *expected*, not as a surprising failure, and reframe the contribution as an
accuracy–cost–governance trade-off (project: ours 16/13 train-min vs periodic 30/24 vs JEL 73/59; rollback/canary),
not "fewer alerts than scheduled retraining". Shrink-and-perturb (Ash & Adams) is a cheap, citable hypothesis for
closing the warm-start gap (future work unless measured).

**F2. On tabular — and especially categorical — AD, shallow/statistical detectors are as good as deep ones, and the
project lacks the right shallow baseline.** ADBench: no unsupervised method is statistically better; Bouman et al.
(JMLR 2024): kNN + EIF suffice; tree models dominate supervised tabular. Field surprisal is a learned conditional form
of AVF (2007) / compression code length (CompreX 2012). Isolation Forest is a poor proxy for this family on one-hot
categorical data. → Add a marginal-frequency (AVF/Σ−log p̂) and a pairwise co-occurrence baseline (seconds on CPU)
before claiming the neural M1 matters; cite MCM (ICLR 2024) and NPT-AD so "masked-feature modelling for tabular AD"
is not presented as novel.

**F3. A little supervision beats the best unsupervised detector; Elliptic is a supervised problem with known
evaluation pitfalls.** ADBench: 1% labelled anomalies lets most semi-supervised methods beat the best unsupervised one;
Weber 2019 / Grinsztajn 2022: trees win on Elliptic-like data (project: XGBoost 0.80 vs ours 0.08). Step-43 is not
caught by label-free monitors (2026 preprint), and Elliptic splits have leakage concerns (DFRWS 2026).
→ Present Elliptic as a negative/limits result for unsupervised CL, use the analyst-feedback labels in a
semi-supervised scorer as the principled next step (future work), and state the strict temporal protocol.

## 4. Bib additions recommended (all verified above)
MCM (ICLR 2024); ADBench (NeurIPS 2022); Bouman et al. (JMLR 2024); Faber et al. (IEEE Access 2024);
Lebichot et al. (ESWA 2024); GDumb (ECCV 2020) or Prabhu et al. (CVPR 2023); Ash & Adams (NeurIPS 2020);
Wild-Time (NeurIPS 2022); AVF (ICTAI 2007) and/or CompreX (CIKM 2012); MemStream (WWW 2022).
Fix: venue for schreyer2022federated; drop or verify preprints.org 202610.1810.

## Sources (fetched/searched)
arxiv.org/abs/2112.13215 · neurips.cc/virtual/2022/58162 · arxiv.org/abs/1709.05254 · ui.adsabs.harvard.edu/abs/2017PNAS..114.3521K ·
papers.nips.cc/paper/8327 · openaccess.thecvf.com (Lomonaco CVPRW 2021) · arxiv.org/abs/2212.11192 · arxiv.org/abs/2106.11959 ·
proceedings.mlr.press/v235/thimonier24a.html · researchr.org/publication/LiuTZ08 · arxiv.org/abs/1603.02754 ·
researchportal.ip-paris.fr (ADWIN) · api.crossref.org/works/10.1145/2523813 · boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf ·
arxiv.org/abs/1908.02591 · proceedings.neurips.cc (Altman 2023) · arxiv.org/abs/1810.03993 · legacy.acfe.com/report-to-the-nations/2020 ·
osfi-bsif.gc.ca/en/guidance/guidance-library/guideline-e-23-model-risk-management-2027-letter · jmlr.org/papers/v13/gretton12a.html ·
arxiv.org/abs/2206.09426 · github.com/Minqi824/ADBench · jmlr.org/papers/v25/23-0570.html · dx.doi.org/10.1007/s10618-015-0444-8 ·
arxiv.org/abs/2009.11732 · arxiv.org/abs/2207.08815 · arxiv.org/abs/2106.03253 · proceedings.iclr.cc (MCM 2024) · iclr.cc/virtual/2022/poster/7127 ·
proceedings.iclr.cc (DTE 2024) · stars.library.ucf.edu (AVF) · andrew.cmu.edu/user/lakoglu/pubs/12-akoglu-anomaly-categoric.pdf ·
doi.org/10.1145/3312739 · dblp TKDE HaririKB21 · arxiv.org/abs/2201.00382 · arxiv.org/abs/2303.07557 · doaj.org (IEEE Access 2024) ·
sciety.org (preprints202601.1931) · arxiv.org/abs/2607.18289 · difusion.ulb.ac.be (Lebichot 2024) · link.springer.com/article/10.1007/s41060-021-00258-0 ·
ecva.net (GDumb) · openaccess.thecvf.com (Prabhu CVPR 2023) · arxiv.org/abs/2211.14238 · arxiv.org/abs/1910.08475 · arxiv.org/abs/1909.08383 ·
arxiv.org/abs/2311.11908 · api.crossref.org/works/10.1007/s10462-024-10995-w · arxiv.org/abs/2609.39215 · arxiv.org/abs/2106.03837 ·
arxiv.org/abs/2504.10229 · arxiv.org/html/2503.24259 · arxiv.org/html/2610.16534 · arxiv.org/abs/2501.12723 · dfrws.org/?p=20997
