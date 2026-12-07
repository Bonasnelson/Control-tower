# 02 — Continual-learning diagnosis, literature, and candidate designs

Research Agent 2 (Continual Learning Specialist). Read-only investigation. Nothing in the repository was changed.
Scratch scripts (read-only analyses, each under 1 min): `<scratchpad>\research\scripts\r2_vocab.py`,
`r2_buffer_cov.py`, `r2_adam_wd.py` (same folder).

Labels: **[project]** = this project's measured numbers. **[new analysis]** = computed here from the project data or
CSVs, seed 0 or the mean of seeds 0–4. **[published]** = result reported in a cited paper. **[hypothesis]** = not measured.

---

## 1. Diagnosis: why does scratch retraining (periodic, JEL) beat continual fine-tuning?

### 1.1 What the code does (facts that matter)
- `train_experience` creates a **new Adam (lr 1e-3, coupled L2 weight decay 1e-5) for every experience** and runs
  **30 full epochs** on (current experience ∪ replay buffer). With ~9k + 2k records and batch 256 this is about 1,300
  steps per experience at full learning rate, with no LR decay and no early stopping.
- Continual model: `MaskedFeatureModel` with one `nn.Embedding` per categorical field (dense gradients), an MLP, and
  **one softmax head per categorical field** (Philadelphia cardinalities 36/10/18/193/**3,598**/30/**1,939**; Chicago
  10/**2,101**/**2,097**/34/46/49). Score = Σ_fields −log p(true value | other fields). So the score depends directly on
  how calibrated the softmax is over the *whole* value vocabulary, including rare values.
- Replay: reservoir of 2,000 records (`random`), refreshed after each experience and concatenated every epoch.
- EWC: online form with summed diagonal Fisher (decay 1), anchor = last parameters, λ = 1e4, Fisher from 2,048
  sampled records. The `ewc` training loss in the CSVs **includes the penalty**.
- Fresh baselines (`stream_baselines.py`): new model, same 30 epochs, on all history (JEL / periodic) or the last 3 /
  last 1 experiences.

### 1.2 The cleanest comparison in the data: E5
At E5 every regime has seen exactly E1..E4. No injected anomaly has entered training yet (they start in E5). The gate
and feedback do not apply to the baselines. Total optimisation steps are also about equal: JEL/periodic run
30 epochs × ~37.6k records ≈ 4.4k steps, and SFT runs 4 × 30 epochs × ~9.3k ≈ 4.4k steps.

| E5 AUPRC, Philadelphia / Chicago [project, `per_experience.md`] | Data used for training |
|---|---|
| SEL 0.34 / 0.59 | E4 only, fresh |
| SFT 0.52 / 0.91 | E1→E4 sequentially |
| FT + replay 0.53 / 0.93 | E1→E4 + 2k memory |
| EWC + replay 0.57 / 0.82 | E1→E4 + 2k + EWC |
| Window-3 0.59 / 0.90 | E2..E4, fresh |
| Periodic 0.65 / 0.97, JEL 0.66 / 0.96 | E1..E4 jointly, fresh |

On Philadelphia, with the **same data, no contamination and about the same compute**, sequential training loses
0.13–0.15 AUPRC against joint training. SFT ranks between SEL and window-3, so its effective memory is about one to two
experiences.

### 1.3 Evidence for each explanation

| Explanation | Verdict | Evidence |
|---|---|---|
| **Forgetting / recency bias in the density estimate** (the model fits p(x) of the most recent experience, not of the whole history) | **Main cause (strongly supported)** | (i) The E5 gap above. (ii) **[new analysis]** By E10, normal records that contain a field value seen in history but *absent from the previous experience*: Philadelphia 9.5%, Chicago 16.4%. Full value combinations seen before but not in the previous experience: 30% / 36%. The share grows over the stream, as Chicago experiences shrink from 9.6k to 4.4k records. A recency-biased model scores these normal records as surprising. Fraud is 20 of ~4.5k records (≈0.4%), so even 1% of such false-high normals swamps the top ranks. (iii) SFT on Chicago falls monotonically from 0.91 (E5) to 0.66 (E10), while EWC stays at 0.88–0.92 and periodic, which is frozen for 3 experiences, stays at 0.92–0.97. (iv) EWC gives the largest gain of any intervention (+0.11 Phil, +0.13 Chic over SFT). |
| **Loss of plasticity** (Dohare et al. 2024) | **Not supported** | SFT's final training loss on the current experience keeps falling (Phil 1.31 → 0.81; JEL on all data 0.88) **[new analysis, 5-seed mean]**, so the network still fits new data easily. The method that is *least* plastic (EWC: total loss stays at 1.17–1.29 Phil, rises to 1.64 Chic) gives the *best* continual results. A periodic model that is stale for 3 experiences stays near JEL (E7 Phil 0.78 vs 0.82). This is a stability problem, not a plasticity problem. |
| **Too little data in memory** (2k buffer vs all history) | **Contributes, but random replay cannot close it** | **[new analysis]** Share of E10 normal records with ≥1 field value absent from the training set: all history 1.3% / 0.2% (Phil/Chic); last experience only 10.7% / 16.6%; last + random 2k buffer 9.0% / 13.7%; last + 4k buffer 8.2% / 10.7%. A uniform reservoir covers the frequent head and misses the long tail of vendors and departments. This fits FT + replay ≈ SFT (0.56 vs 0.55 Phil) and the modest gains from buffer 4,000 (0.68 Phil) and from the diversity / high-error rules (0.67 Phil), which both pick tail records. Chicago does not respond the same way (buffer 4,000 gives 0.75) — noisy, 3 seeds. |
| **Overfitting to recent experiences** (30 epochs at lr 1e-3 on 4–9k records) | **Likely contributor; cannot be separated from forgetting** | SFT reaches a *lower* training loss on the current experience than JEL does on all data, but ranks worse. The smallest experiences (Chicago E7–E10) show the steepest SFT decline. No run varies epochs or LR during continual updates, so this cannot be isolated. |
| **Optimizer state / coupled weight decay** | **Plausible mechanism [hypothesis + toy check]** | A fresh Adam is created for every experience, with coupled L2 (`weight_decay` in `torch.optim.Adam`). When a value is absent from the current experience, its embedding row gets only the wd·θ gradient, and Adam normalises that to a step of ≈ lr per step no matter how small wd is (Loshchilov & Hutter 2019 analyse this coupling). **Toy check [new analysis, not the project model]:** with Adam(lr 1e-3, wd 1e-5) and 1,050 steps in which only 100 of 1,000 rows are used, the unused rows shrank from mean \|w\| 0.80 to 0.24. Separately, the softmax gradient pushes down head biases of absent values (−0.40 vs +0.32 for used ones). The first effect is an artifact of the setup and does not happen in JEL. There, each row gets data gradients every epoch and Adam's second moment keeps their scale. EWC partly counters it, but only for parameters with non-zero Fisher: embedding rows of rare values not in the 2,048-record Fisher sample get no protection. **Not yet measured on the real model.** |
| **Contamination by injected anomalies** | **Not the explanation for the gap** | The gap is already present at E5, before any anomaly is trained on. JEL also trains on all anomalies and still wins. |
| **Compute** | **Not the explanation** | Steps are about equal at E5 (§1.2). JEL wins at equal compute. Periodic uses about 2× the training minutes of "ours". |

### 1.4 What the existing data can and cannot tell apart
- **Can:** forgetting/recency vs contamination (E5); forgetting vs plasticity loss (training-loss trend + EWC);
  "replay helps a lot" vs "random replay barely helps" (FT + replay ≈ SFT); that the stream drifts only weakly (stale
  periodic and near-frozen EWC models stay good; JEL ≈ periodic).
- **Cannot:** (a) parameter-level forgetting vs the optimizer artifact (no run with AdamW / wd = 0 / persistent optimizer
  state); (b) forgetting vs within-experience overfitting (no run varying epochs or LR); (c) head-prior miscalibration
  vs representation drift (no logit-prior correction or frozen-encoder run); (d) whether EWC helps by protecting
  *knowledge* or simply by *freezing* the model near its E1–E2 solution. The λ sweep (1e3 → 1e4 → 1e5: Phil
  0.67/0.73/0.72, Chic 0.85/0.88/0.78) and the loss trend suggest strong freezing. A "train on E1, freeze forever"
  baseline was never run and would settle (d).

### 1.5 One-paragraph diagnosis
This is not a classic multi-task CL problem. It is **density estimation on a weakly drifting, heavy-tailed categorical
stream**. Each experience is a small sample from nearly the same population, and the correct target at time t is roughly
the *cumulative* (or slowly discounted) distribution, not the latest batch. Sequential fine-tuning with a fresh Adam,
30 epochs and a uniform 2k memory gives a recency-biased p(value | context). Normal records carrying old-but-recurring
tail values then look anomalous, while fraud is only about 0.4% of records. Joint retraining sees the whole tail, so it
wins at equal compute. EWC helps because stability is what this stream rewards. SEL is worst because it sees the least
tail, and window-3 falls in between. These sit in the order predicted by "how much of the history's value distribution
the model saw".

---

## 2. Literature survey (all citations verified on arXiv / publisher / proceedings pages)

| Method | Citation | Core idea and formula | Cost | Relevance here |
|---|---|---|---|---|
| **EWC** | Kirkpatrick, Pascanu, Rabinowitz, et al., *PNAS* 114(13):3521–3526, 2017. DOI [10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114); arXiv [1612.00796](https://arxiv.org/abs/1612.00796) | Quadratic pull toward old parameters, weighted by the diagonal Fisher: L = ℓ_t(θ) + (λ/2) Σ_i F_i (θ_i − θ*_i)² | One Fisher pass per experience, 2× parameter memory | Already used. Largest single gain. Leaves tail embedding rows unprotected (F≈0 when not sampled). |
| **Online EWC** | Schwarz, Czarnecki, Luketina, Grabska-Barwinska, Teh, Pascanu, Hadsell, "Progress & Compress", *ICML* 2018, PMLR 80:4528–4537. arXiv [1805.06370](https://arxiv.org/abs/1805.06370) (Sec. 4, Eqs. 8–9) | F*_i = γ F*_{i−1} + F_i; penalty ½‖θ − θ*_{i−1}‖²_{γF*_{i−1}}; γ<1 lets old knowledge fade gradually | Same as EWC, constant in #tasks | The repo uses γ = 1. A γ<1 sweep is the natural knob for weak drift (not run). |
| **SI** | Zenke, Poole, Ganguli, *ICML* 2017, PMLR 70:3987–3995. arXiv [1703.04200](https://arxiv.org/abs/1703.04200) | Importance ω_k = Σ_t −g_k Δθ_k / (Δ_k² + ξ), computed online along the trajectory; same quadratic penalty | Nearly free (no extra pass) | Same family as EWC. Path-integral importance would protect rows that *were* updated even if absent from a Fisher sample. |
| **MAS** | Aljundi, Babiloni, Elhoseiny, Rohrbach, Tuytelaars, *ECCV* 2018. DOI [10.1007/978-3-030-01219-9_9](https://doi.org/10.1007/978-3-030-01219-9_9); arXiv [1711.09601](https://arxiv.org/abs/1711.09601) | Ω_k = mean ‖∂‖f(x)‖²₂/∂θ_k‖, unsupervised (output sensitivity) | One pass | Label-free, a natural fit for AD. Can use the per-field surprisal vector as f. |
| **Reservoir sampling / ER** | Vitter, *ACM TOMS* 11(1):37–57, 1985, DOI [10.1145/3147.3165](https://doi.org/10.1145/3147.3165); Chaudhry et al., "On Tiny Episodic Memories in Continual Learning", arXiv [1902.10486](https://arxiv.org/abs/1902.10486), 2019; Rolnick, Ahuja, Schwarz, Lillicrap, Wayne, "Experience Replay for Continual Learning", *NeurIPS* 2019, arXiv [1811.11682](https://arxiv.org/abs/1811.11682) | Uniform memory; train on (E_t ∪ M). Chaudhry et al. [published]: even tiny memories are strong | Memory \|M\|; compute ∝ \|E_t\|+\|M\| | Already used. Uniform sampling misses the tail (§1.3), so coverage, not size, is what is missing. |
| **DER / DER++** | Buzzega, Boschini, Porrello, Abati, Calderara, *NeurIPS* 2020. arXiv [2004.07211](https://arxiv.org/abs/2004.07211) | Store logits z with each buffered x: L = ℓ_t + α‖f_θ(x′) − z′‖² (+ β ℓ(x″, y″) for DER++) | Memory × output dim | Very apt: the "logits" are the per-field predictive distributions that *are* the anomaly score. Distilling them preserves the old density directly. |
| **GEM / A-GEM** | Lopez-Paz & Ranzato, *NeurIPS* 2017, arXiv [1706.08840](https://arxiv.org/abs/1706.08840); Chaudhry, Ranzato, Rohrbach, Elhoseiny, *ICLR* 2019, arXiv [1812.00420](https://arxiv.org/abs/1812.00420) | A-GEM: if gᵀg_ref < 0, project g̃ = g − (gᵀg_ref / g_refᵀg_ref) g_ref | One extra gradient per step | Low priority. Interference is not the issue: SFT already fits the new data; the problem is the missing tail. |
| **LwF / distillation** | Li & Hoiem, *ECCV* 2016 (LNCS 9908:614–629), arXiv [1606.09282](https://arxiv.org/abs/1606.09282) | L = ℓ_new + λ_o KL(p_old(·\|x) ‖ p_θ(·\|x)) on *new* data | One extra forward of the old model | Distilling on new data does not cover absent tail values. A buffer is needed (→ DER). |
| **Parameter isolation (PackNet)** | Mallya & Lazebnik, *CVPR* 2018, DOI 10.1109/CVPR.2018.00810, arXiv [1711.05769](https://arxiv.org/abs/1711.05769) | Prune, freeze surviving weights, train freed weights; task masks | Needs task IDs at test time | Poor fit: there are no task IDs, and the "task" is the same over the whole stream. |
| **Dynamic architectures** | Rusu et al., "Progressive Neural Networks", arXiv [1606.04671](https://arxiv.org/abs/1606.04671), 2016; Yoon, Yang, Lee, Hwang, "DEN", *ICLR* 2018, arXiv [1708.01547](https://arxiv.org/abs/1708.01547) | Add columns/units per task; lateral connections | Grows with #tasks | Poor fit for the same reason. Only new *vocabulary rows* need to grow, and embeddings already have them. |
| **Warm-starting / shrink & perturb** | Ash & Adams, "On Warm-Starting Neural Network Training", *NeurIPS* 2020 (33:3884–3894), arXiv [1910.08475](https://arxiv.org/abs/1910.08475) | Before retraining on the grown dataset: θ ← λθ + ε, ε∼N(0,σ²). Closes the warm-start generalisation gap [published, image classifiers] | Same as a retrain, but converges in fewer epochs | Key to a cheaper "JEL": warm-start cumulative retraining with few epochs. |
| **Training regime** | Mirzadeh, Farajtabar, Pascanu, Ghasemzadeh, *NeurIPS* 2020, arXiv [2006.06958](https://arxiv.org/abs/2006.06958) | LR decay, dropout and batch size shape minima width, which affects forgetting [published] | Free | Supports the "30 epochs at constant lr 1e-3 with a fresh optimizer" concern. |
| **Coupled vs decoupled weight decay** | Loshchilov & Hutter, *ICLR* 2019, arXiv [1711.05101](https://arxiv.org/abs/1711.05101) | AdamW: θ ← θ − η(m̂/(√v̂+ε) + w θ) instead of adding wθ to g | Free | Explains the toy shrinkage of unused embedding rows (§1.3). |
| **Plasticity** | Dohare et al., *Nature* 632:768–774, 2024, DOI [10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7); Kumar, Marklund, Van Roy, "L2 Init", *CoLLAs* 2024 (PMLR 274:410–430), arXiv [2308.11958](https://arxiv.org/abs/2308.11958) | Continual backprop (reinit unused units); L2 Init: λ‖θ − θ₀‖² | Small | Not the bottleneck here (§1.3), cited to rule it out. |
| **Classifier bias toward recent classes** | Wu et al., "Large Scale Incremental Learning" (BiC), *CVPR* 2019, arXiv [1905.13260](https://arxiv.org/abs/1905.13260); Menon et al., "Long-tail learning via logit adjustment", *ICLR* 2021, arXiv [2007.07314](https://arxiv.org/abs/2007.07314) | BiC: affine correction of the new-class logits; logit adjustment: logit_c + τ log π_c | Closed form / 2 params | The softmax heads here are classifiers over vocabularies whose frequencies drift. Prior correction is a cheap, targeted fix. |
| **Simple memory baselines win** | Prabhu, Torr, Dokania, "GDumb", *ECCV* 2020, DOI [10.1007/978-3-030-58536-5_31](https://doi.org/10.1007/978-3-030-58536-5_31); Prabhu et al., "Computationally Budgeted CL: What Does Matter?", *CVPR* 2023, arXiv [2303.11165](https://arxiv.org/abs/2303.11165) | GDumb: retrain from scratch on memory. Budgeted CL [published]: under compute limits no CL method beat uniform sampling from memory | — | Published evidence that this project's finding (retraining ≥ CL) is the norm, not a failure. |
| **Taxonomy** | van de Ven, Tuytelaars, Tolias, *Nat. Mach. Intell.* 4:1185–1197, 2022, DOI [10.1038/s42256-022-00568-3](https://doi.org/10.1038/s42256-022-00568-3) | Task- / domain- / class-incremental | — | This stream is domain-incremental (same task, shifting input), not class-incremental. |
| **CL for AD (audit)** | Hemati, Schreyer, Borth, "Continual Learning for Unsupervised Anomaly Detection in Continuous Auditing of Financial Accounting Data", AAAI-22 Workshop on AI in Financial Services, arXiv [2112.13215](https://arxiv.org/abs/2112.13215); follow-up Schreyer, Hemati, Borth, Vasarhelyi, "Federated Continual Learning to Detect Accounting Anomalies in Financial Auditing", arXiv [2210.15051](https://arxiv.org/abs/2210.15051), 2022 | AE + SFT/EWC/replay on journal-entry streams. JEL is the reference "lower bound" on false positives (as used in this repo) | — | The project's base. Their own framing already puts JEL as the target, not something CL is expected to beat. |
| **CL for AD (other)** | Faber, Corizzo, Sniezynski, Japkowicz, "Lifelong Continual Learning for Anomaly Detection", *IEEE Access* 12:41364–41380, 2024, arXiv [2303.07557](https://arxiv.org/abs/2303.07557); Dalle Pezze, Anello, Masiero, Susto, "Continual Learning Approaches for Anomaly Detection", arXiv [2212.11192](https://arxiv.org/abs/2212.11192) (images, compressed replay); Belham et al., "Deep evolving semi-supervised anomaly detection", arXiv [2412.00860](https://arxiv.org/abs/2412.00860), 2024 (VAE + generative replay with outlier rejection; compared with joint upper bound and EWC); Herurkar, Raue, Folz, Hees, Dengel, "TaskFusion: Continual AD for Heterogeneous Tabular Data", arXiv [2606.11844](https://arxiv.org/abs/2606.11844), 2026 (tabular, distilled replay; preprint, not peer reviewed) | — | — | Tabular CL-for-AD remains thin. None of these studies a weakly drifting single-population stream with an injected-anomaly protocol, so the "recency-bias of a density estimator" diagnosis is a usable discussion point (novelty unverified beyond this search). |

---

## 3. Candidate CL designs (hypotheses. None has been measured.)

Notation: E_t = experience t; H_t = E_1 ∪ … ∪ E_t; ℓ(x;θ) = masked-field loss; s(x) = Σ_j −log p_θ(x_j | x_{−j}).
The target the evidence points to is the cumulative likelihood L_cum(θ) = (1/|H_t|) Σ_{x∈H_t} ℓ(x;θ).

### D1. Warm-started cumulative update ("cheap JEL") — highest prior probability of success
At each experience t: θ ← λθ_{t−1} + ε (shrink & perturb, λ≈0.6–0.9, σ≈0.01·init std; λ=1, σ=0 is a plain warm
start). Then train **k ≪ 30 epochs** (k = 3–5) on **all of H_t**, or on a coverage memory (D2) if storage is truly
limited, with AdamW (decoupled wd) and cosine LR decay to 0.
- Cost: ≈ k/30 of JEL per update. JEL is 73 / 59 min per run, so k = 4 gives about 10 / 8 min, below "ours"
  (16 / 13) **[estimate]**.
- Rationale: it optimises the right objective (L_cum) and keeps the warm start's head start. Ash & Adams
  [published] show shrink-perturb removes the warm-start generalisation penalty.
- **Falsified if** (3 fresh seeds, e.g. 5–7, because 0–4 are contaminated) the Philadelphia AUPRC at E5 is not ≥ 0.62 and
  the mean over E5–E10 is not within 0.03 of JEL, or if training minutes are not below periodic's.
- Caveat: this is *retraining on all data*, not CL in the strict memory-bounded sense (see §4).

### D2. Coverage-weighted replay + per-value prior correction (memory-bounded CL)
1. **Coverage memory M** (|M| ≤ B): keep a reservoir, and also make sure every (field, value) pair seen so far with
   count ≥ c_min has at least one exemplar (greedy set cover over value pairs. One record covers 7 fields, so Philadelphia
   needs ≤ 3.6k records for full coverage; Chicago fewer per field). Keep exact running counts n_j(v) over H_t (a few KB).
2. **Unbiased weighting** (Horvitz–Thompson): give each replayed record the weight w_x = 1/π_x, where π_x is its
   inclusion probability. Then L̂ = Σ_{x∈E_t} ℓ(x) + Σ_{x∈M} w_x ℓ(x) is an unbiased estimate of |H_t|·L_cum, and the
   coverage records do not inflate rare values.
3. **Prior correction at scoring time** (logit adjustment, Menon et al. 2021): logit′_{j,v} = logit_{j,v} +
   τ[log π̂^{hist}_j(v) − log π̂^{train}_j(v)], where π̂^{hist} comes from the running counts and π̂^{train} from the
   (weighted) last training set. This fixes the softmax prior drift in closed form.
4. Use AdamW (or wd = 0 on embeddings), keep the Adam state across experiences, and use 5–10 epochs with LR decay.
- Cost: a little above FT + replay (memory 3–4k records ≈ 0.2 MB), far below periodic.
- **Falsified if** E5 Philadelphia AUPRC is not > 0.60 (it must beat EWC+replay's 0.57 at the clean point) **and** the
  value-coverage gap metric (§1.3: share of normal records with an unseen value) does not drop to ≤ 3% while AUPRC
  stays flat. That outcome would refute the coverage mechanism itself.
- Cheap mechanistic pre-test (≈ 1 seed × 2 datasets): rerun SFT with **only** (4) changed, AdamW and a persistent
  optimizer. If the E5 gap halves, the optimizer artifact is confirmed. If not, it is refuted.

### D3. Dark-experience distillation of the predictive density (DER++ adapted to masked models)
For each buffered x′, store at insertion time the single-field-masked log-probabilities z′_j = log p_{θ_old}(· | x′_{−j})
(top-k entries plus the true value's entry to bound memory). Train with
L = Σ_{x∈E_t} ℓ(x) + α Σ_{x′∈M} Σ_j KL(softmax(z′_j) ‖ p_θ(· | x′_{−j})) + β Σ_{x″∈M} ℓ(x″),
optionally plus online EWC with γ < 1 for the shared MLP.
- Rationale: it keeps the old *density* directly (which is the anomaly score), not just the parameters, and with γ<1 it
  still adapts to real drift.
- Cost: one extra forward over M per epoch; memory ≈ |M|·F·(k+1) floats (2k × 7 × 33 ≈ 1.8 MB for k = 32).
- **Falsified if** it does not beat EWC + replay (0.68 / 0.90) by ≥ 0.03 on Philadelphia with 3 fresh seeds, or if it
  needs more compute than periodic.

Recommended order if any is run: the D2 step-4 pre-test (cheapest, and it explains a mechanism) → D1 (most likely to
match JEL) → D3 (most "CL", most uncertain). Each 3-seed × 2-city check costs roughly 1–2 h of wall clock on the given
CPU budget. D3 should probably be marked future work.

---

## 4. Is the continual-learning framing appropriate?
- **Partly no.** CL is motivated by (i) a non-stationary target where old data mislead, and (ii) a ban or limit on
  storing history. Here (i) is weak: stale models stay good, near-frozen EWC models do well, and JEL ≈ periodic. (ii)
  does not hold for audit data: the full history is about 180k × 8 integers (a few MB) and must be retained for audit
  anyway. Under those conditions JEL is a near-upper bound by construction. Hemati et al. 2022 already used it as the
  reference bound, and GDumb (2020) / Budgeted CL (2023) [published] report that memory-based retraining beats CL
  methods under realistic budgets.
- **What CL can honestly offer here** is **compute and latency**: cheaper, more frequent updates, plus governance. The
  right evaluation is therefore **compute-matched** (AUPRC vs training minutes, a Pareto plot), not "beat JEL". On that
  axis, "ours + EWC" (0.72 at 23 min) sits between SFT and periodic (0.76 at 30 min) on Philadelphia. It does not
  dominate.
- Better framing for the report: "**incremental density estimation for a slowly drifting, long-tailed categorical stream**;
  the failure of fine-tuning is recency bias in the tail of the value distribution". This is backed by the new value
  coverage analysis (9.5–16.4% of normal E10 records carry a value missing from the previous experience).
- Elliptic: all unsupervised methods sit at or below chance (0.08 vs 0.128), so CL choices cannot be judged there. The
  CL analysis should rest on the cities.

## 5. Threats and caveats
- All per-experience numbers are seeds 0–4 (contaminated by repeated inspection). The new analyses use seed 0 data
  splits; the stream records are the same for all seeds.
- The EWC "loss" in the CSVs includes the penalty, so it bounds the reconstruction loss from above only.
- The optimizer/weight-decay mechanism is shown on a toy embedding model, not on `MaskedFeatureModel`.
- The Chicago buffer-size ablation (4k worse than 2k) contradicts the coverage story for Chicago. With 3 seeds and std
  0.09 it is inconclusive.
