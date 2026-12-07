# 10 — Mathematical optimization: training objective, scoring math, formulation limits

Agent 10 (Mathematical Optimization Specialist). Read-only investigation. Two short read-only scripts were run
(`scratchpad/research/scripts10/vocab_check.py`, `chi_other.py`, each < 1 min). Every number marked **[measured here]**
comes from those scripts or from existing result files; everything marked **[derived]** is analysis of the code, not a
measurement; proposals are **hypotheses**.

Code read: `src/controltower/models/masked.py`, `training/loop.py`, `training/strategies.py`, `scoring.py`,
`drift.py`, `governance.py::build_canary`, `data/payments.py`, `data/elliptic*.py`, `configs/train.yaml`,
`configs/{philadelphia,chicago}.yaml`, `configs/scenarios/linear_spread.yaml`, `scripts/run_pipeline.py` (load/hook parts).

---

## 1. The exact objective (as implemented)

### 1.1 Encoding (`data/payments.py::encode`, `elliptic_adapter.py::to_tabular`)
A city record is x = (c_1..c_{Fc}, u_1..u_{Fn}) with Fc categorical codes and Fn = 1 numeric field (amount).

* **Vocabulary**: for each categorical field j, V_j = sorted unique values of that column over the **whole processed
  table** (all 180,884 Philadelphia / 134,763 Chicago rows of the top-10 departments, *including* rows that never enter
  any experience and *including* all 200 injected anomalies). Built once, before the stream. It is **not** built from E1.
  Cardinalities |V_j| [measured here]: Phil fm 36, dept 10, char_ 18, sub_obj 193, vendor 3,598, doc_ref 30,
  contract 1,939 (Σ = 5,824). Chicago dept 10, vendor 2,101, contract 2,097, voucher 34, year 46, month 49.
* **Chicago `max_vocab: 2000`**: values outside the top-1,999 become `__OTHER__`, **except** values occurring in rows whose
  `group_key` is an anomaly group — these are always kept (`keep |= set(col[df["group_key"].isin([GLOBAL, LOCAL])])`).
  That is a **label-dependent preprocessing step** (see §2.1).
* **Numeric**: min–max over the full table (also including injected anomalies): ũ = (u − min)/(max − min).
  Not binned. (The brief's "amount bins" does not match the code: amount is one continuous field.)
* **Elliptic**: 165 numeric features, z-scored with **E1 statistics only**, clipped to ±10; no categorical fields. This
  part is leakage-free.

### 1.2 Model (`MaskedFeatureModel`)
Tokens t_j = E_j[c_j] ∈ R^16 (nn.Embedding, init N(0,1)) for categorical fields, t_j = ũ_j w_j + b_j for numeric ones.
Mask m ∈ {0,1}^F, m_j ~ Bernoulli(ρ = 0.3) i.i.d., conditioned on Σ_j m_j ≥ 1 (one field forced if none drawn).
Masked tokens are replaced by a learned per-field vector μ_j:  t̃_j = m_j μ_j + (1 − m_j) t_j.
z = Enc(vec(t̃)) ∈ R^32 (Linear–GELU–Dropout(0.1) stack 16F→256→128→32), h = Dec(z) ∈ R^256 (32→128→256, GELU).
Per-field heads: categorical p_θ(c | x̃) = softmax(W_j h + b_j) over |V_j| classes; numeric û_j = a_j^T h + β_j.

Per-field error  ℓ_j(x, m; θ) = −log p_θ(c_j | x̃_m)  (categorical),   (û_j − ũ_j)^2  (numeric).

Parameter count [derived from cardinalities]: heads 257·Σ|V_j| dominate → ≈ 1.70 M (Philadelphia), ≈ 1.29 M (Chicago),
for ≈ 9,000 + 2,000 (replay) records per experience.

### 1.3 Per-experience training objective
For a mini-batch B (|B| = 256) the masked-feature-modelling loss is a **mask-weighted mean over masked tokens**:

  L_MFM(θ; B) = Σ_{i∈B} Σ_j m_ij ℓ_j(x_i, m_i; θ) / Σ_{i∈B} Σ_j m_ij .

Experience e trains on D_e = G_e(E_e) ∪ M_{e−1} ∪ C_{e−1}: the records of E_e that the drift gate keeps, the replay
buffer (2,000, reservoir), and analyst-confirmed normals (M4 enters via `replay_indices`). It minimises

  J_e(θ) = E_{B ⊂ D_e, m}[ L_MFM(θ; B) ]  +  (λ/2) Σ_k F̄_k^{(e−1)} (θ_k − θ*_{e−1,k})^2   [EWC variants only]

with λ = 10^4, and with **coupled** L2 weight decay 10^−5 inside Adam (`torch.optim.Adam(weight_decay=…)` adds wd·θ to
the gradient, it is not AdamW).

Optimizer: Adam(lr 10^−3, default β, ε), **re-created at every experience** (moment estimates and bias-correction
reset), no LR schedule, **30 fixed epochs** (the `patience` argument exists but the pipeline does not pass it), replay
records re-appended every epoch. ≈ (9,000+2,000)/256 × 30 ≈ 1,300 Adam steps per experience [derived].

EWC (`strategies.EWC`, "online EWC, decay 1"): after experience s,
  F̂^{(s)}_k = (1/n_b) Σ_{b=1}^{n_b} ( ∂_k L_MFM(θ*_s; B_b, m_b) )^2,  |B_b| = 64, n_b = 2048/64 = 32, model in eval mode,
  F̄^{(e)} = Σ_{s≤e} F̂^{(s)},  anchor θ*_e = parameters at the end of experience e.
Note: the square is taken of the **mini-batch-mean gradient**, not of per-sample gradients, and on the model's own
loss with the *observed* targets (empirical Fisher), with a random mask per batch; D for the Fisher is the gated
experience only (no replay).

### 1.4 Score
For record x, mask exactly one field at a time (e_j = one-hot):

  s(x) = Σ_j ℓ_j(x, e_j; θ) = − Σ_{j∈cat} log p_θ(c_j | x_{−j}) + Σ_{j∈num} (û_j(x_{−j}) − ũ_j)^2 .

The categorical part is a **negative pseudo-log-likelihood** (Besag-style product of full conditionals); the numeric
part equals a Gaussian NLL with fixed variance σ² = 1/2 up to an additive constant. So s(x) is a sum of
incommensurable units (nats vs. squared min-max units) with implicit, untuned weights.
M4 then rescales: s'(x) = s(x)·(1 − γ·1[min_{n∈C} ‖z(x) − z(n)‖ ≤ ε]), γ = 0.5. Elliptic: s(x) = Σ_j (û_j − x_j)^2 over
165 standardised features (masked-regression error, equal weights).

Train/score mismatch [derived]: training conditions on ≈ 70% of fields (mean 0.3·F masked); scoring conditions on all
F−1 other fields. The conditionals queried at test time are therefore the "easiest" ones, which are seen in training only
for rows where a single field happened to be masked (P ≈ F·0.3·0.7^{F−1} ≈ 0.20 for F = 8).

---

## 2. Formulation-level limitations

### 2.1 Information leakage in the encoding (most important finding)
1. **Transductive closed vocabulary (both cities).** Every future value — including the 100 "GLOBAL ANOMALY VENDOR i"
   strings and the `GLOBAL_RARE_<field>_i` values — has its own embedding row and its own output class from E1 on.
   A class that never occurs in training receives only the negative softmax gradient (∂ℓ/∂logit_k = p_k > 0), so its
   logit is pushed down monotonically for the whole stream [derived]; −log p of a never-seen value therefore grows with
   the number of optimizer steps rather than being a calibrated "novelty" probability. A deployable system would have to
   map unseen values to an UNK slot whose probability must itself be learned. Without labels this is *transductive*
   knowledge of the value set, not label leakage — but it is a closed-world assumption the report should state.
   Scale of the issue [measured here, seed 0, normals only]: share of normal records with ≥ 1 value unseen in all
   earlier experiences — Phil 9.1% (E2), 2.5% (E5), 1.3% (E10); Chicago 9.7% (E2), 1.1% (E5), 0.2% (E10). 17% of
   Philadelphia vendor classes and 6% of contract classes never appear in any experience (pure "negative" classes).
2. **Chicago: label-dependent vocabulary cap.** Without the anomaly-keep rule, all 100 global-anomaly vendor values
   and 27 contract values that occur only in anomaly rows would have been mapped to `__OTHER__`, which is a common
   value (3.7% of normal vendors, **39.8% of normal contract numbers**) [measured here]. The cap rule therefore uses the
   injected-anomaly labels to keep the anomalies' signature fields distinct. This plausibly inflates Chicago
   global-anomaly detection (the headline Chicago AUPRC 0.79–0.94). Not measured — see Proposal P1.
3. **Numeric min–max over the full table** (incl. future experiences and anomalies). Mild look-ahead; the bigger problem
   is scale: normal amounts have median 0.0008, q99 0.008 (Phil) / 0.022 (Chicago) [measured here]; global-anomaly
   amounts start at 0.11 / 0.21. With squared error, the amount field contributes at most O(1) per record versus
   categorical surprisals of tens of nats (canary thresholds in the CSVs are ≈ 25–29), i.e. **the amount field is
   nearly invisible to the score** [derived]. Elliptic uses E1-only statistics and is fine.

### 2.2 Training on contaminated data
The gate removes records only in "anomaly" / unconfirmed "regime change" experiences. From `gate_reports`
in `results/final/*_audit.json` [measured here; 5 seeds × 120 in-stream injected anomalies (E5–E10) = 600]:

| run | injected anomalies excluded from training | share trained on |
|---|---|---|
| Philadelphia full | 100 / 600 | 83% |
| Philadelphia full+EWC | 40 / 600 | 93% |
| Chicago full | 79 / 600 | 87% |
| Chicago full+EWC | 0 / 600 | 100% |

So the objective is effectively the plain (non-robust) MFM loss on contaminated data. However, under predict-then-learn
each anomaly is scored *before* it is trained on, and the injected anomalies are drawn independently, so contamination
can only hurt detection of *later, similar* anomalies. That is consistent with the no-gate ablation (0.61/0.79 vs 0.61/0.82):
**in this benchmark contamination is a weak lever**; it would matter more for recurring real fraud patterns (same vendor,
same scheme). A 1.7 M-parameter model trained 30 epochs can memorise individual local-anomaly combinations, which
would suppress the score of a repeat — not tested.

### 2.3 Optimizer reset and fixed 30 epochs
* Re-creating Adam resets m, v and bias correction; Adam's first steps have magnitude ≈ lr in *every* coordinate with
  non-zero gradient regardless of gradient scale — a parameter "kick" at each boundary. This matches the
  task-boundary forgetting described as the *stability gap* (De Lange et al., ICLR 2023), which they show for replay
  and regularisation methods alike. The canary is evaluated only at experience end, so it sees the end state, but
  30 epochs on ~9k fresh records is long enough to move far from the previous solution; the high rollback count
  without EWC (4.2 / 3.4 of 9) and near-zero with EWC (0.6 / 0.0) is consistent with "too much plasticity per experience"
  [interpretation, not tested]. Mirzadeh et al. (NeurIPS 2020) show that training-regime choices (LR decay, batch size,
  dropout) alone change forgetting substantially.
* **Coupled L2 + Adam on unused rows** [derived]: for an embedding row with zero data gradient, the gradient is
  wd·θ, which Adam normalises to a step of ≈ lr·sign(θ). Over ≈ 1,300 steps an N(0,1) entry is driven to ≈ 0, so
  embeddings of not-yet-seen values collapse to the zero vector — the input side of "UNK" is implicitly zero.
  Harmless, but it means weight decay here is not a "small" regulariser.
* No early stopping, no validation split: the per-experience optimum is an over-fit of the current experience plus a
  fixed 2,000-record buffer (replay share ≈ 18%).

### 2.4 Calibration of the per-field softmax and of the sum
* Score = Σ_j −log p_j: fields with large |V_j| (vendor, contract) have larger typical surprisal and dominate; the sum
  has no per-field normalisation. Modern nets are over-confident (Guo et al., ICML 2017); in AD terms over-confidence
  inflates surprisal of *rare-but-normal* values (new vendors), which compete with the 20 injected anomalies for the
  top 1% — 1.3% of Phil E10 normals (~ 60–120 records) carry a never-seen value [measured here], i.e. several times
  the number of anomalies.
* Unseen-class logits keep decreasing with training (2.1.1), so the score scale drifts across experiences; the canary
  threshold re-calibration partly absorbs this.
* Label smoothing (Müller et al., NeurIPS 2019) bounds logits and improves calibration but also caps surprisal of
  truly novel values at ≈ −log(α/|V|), which would hurt the global anomalies; temperature scaling per field (one scalar
  per head, Guo et al.) changes ranking only across fields, not within a field.

### 2.5 EWC details
* Empirical Fisher of the mini-batch mean gradient: near convergence the batch-mean gradient → 0, so F̂ is roughly
  1/|B| of the per-sample empirical Fisher and is a poor curvature proxy (Kunstner et al., NeurIPS 2019). λ = 10^4 was
  tuned by a "penalty ≈ loss" sanity run, which effectively absorbs this scale — λ is not interpretable as a prior
  precision.
* Fishers are summed with decay 1 (online EWC of Schwarz et al., ICML 2018 uses a decay γ ≤ 1), so stiffness grows
  ~linearly in e: plasticity falls monotonically over the stream. With a decaying target department this is
  a mismatch (old departments' stats are protected forever).
* The Fisher is computed on contaminated, gated data, and the random mask adds variance (32 batches only).

### 2.6 Elliptic
Score is an unweighted sum of 165 squared errors on clipped z-scores; features with heavy tails or post-E1 variance
change dominate. Below-chance AUPRC is consistent with "illicit = not unusual in feature space"; this is a target
mismatch, not an optimisation issue — out of scope here.

---

## 3. Literature (all verified on arXiv / proceedings pages, Dec 2026)

| Paper | Verified at | Relevance |
|---|---|---|
| Qiu, Li, Kloft, Rudolph, Mandt. *Latent Outlier Exposure for Anomaly Detection with Contaminated Data*. ICML 2022, PMLR 162:18153–18167 | arXiv:2202.08088; proceedings.mlr.press/v162/qiu22b | Objective L(θ,y) = Σ_i (1−y_i) L_n^θ(x_i) + y_i L_a^θ(x_i), Σ y_i = αN; hard LOE (y∈{0,1}) and soft LOE (y∈{0,0.5}); for NTL/ICL backbones L_a = −Σ log(1−p_k). Includes a "Refine" baseline (drop top-α per batch). Published result: LOE beats Refine and Blind on 30 tabular sets (their numbers, not ours). |
| Shen & Sanghavi. *Learning with Bad Training Data via Iterative Trimmed Loss Minimization*. ICML 2019, PMLR 97:5739–5748 | arXiv:1810.11874 | Trimmed loss: alternate "keep lowest-loss fraction" / refit. Theory for simple models. |
| Kumar, Packer, Koller. *Self-Paced Learning for Latent Variable Models*. NeurIPS 2010, 1189–1197 | papers.nips.cc/paper/3923 | Easy-first sample weighting with annealed threshold — soft version of trimming. |
| Zhou & Paffenroth. *Anomaly Detection with Robust Deep Autoencoders*. KDD 2017, doi 10.1145/3097983.3098052 | arXiv:1704.06743 | RPCA-style split X = L_D + S with ℓ1 / ℓ2,1 penalty on S; robust AE for contaminated training. |
| Thimonier et al. *Beyond Individual Input for Deep Anomaly Detection on Tabular Data*. ICML 2024, PMLR 235:48097–48123 | arXiv:2305.15121 | Masked-feature reconstruction AD on tabular data (NPT-AD) — closest published analogue to M1's score. |
| Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks*. ICML 2017, PMLR 70:1321–1330 | arXiv:1706.04599 | Over-confidence; temperature scaling. |
| Müller, Kornblith, Hinton. *When Does Label Smoothing Help?* NeurIPS 2019 | arXiv:1906.02629 | Label smoothing improves calibration, alters logits. |
| De Lange, van de Ven, Tuytelaars. *Continual Evaluation for Lifelong Learning: Identifying the Stability Gap*. ICLR 2023 | arXiv:2205.13452 | Transient forgetting at task boundaries for replay/regularisation methods. |
| Mirzadeh, Farajtabar, Pascanu, Ghasemzadeh. *Understanding the Role of Training Regimes in Continual Learning*. NeurIPS 2020 | arXiv:2006.06958 | LR decay / batch size / dropout widen minima, reduce forgetting. |
| Kunstner, Balles, Hennig. *Limitations of the Empirical Fisher Approximation for Natural Gradient Descent*. NeurIPS 2019 | arXiv:1905.12558 | Empirical Fisher ≠ Fisher; poor curvature proxy. |
| Schwarz et al. *Progress & Compress*. ICML 2018, PMLR 80:4528–4537 | arXiv:1805.06370 | Online EWC (running Fisher with decay). |
| Lai, Zhao, Zhu, Lin, Zhang, Meng. *Pareto Continual Learning*. AAAI (2025) | arXiv:2503.23390; ojs.aaai.org/…/33981 | Stability–plasticity as a multi-objective problem, preference-conditioned. Future work only. |

---

## 4. Proposals (hypotheses; nothing below has been measured)

### P1 — Label-free, causal encoding with a learned UNK class (validity fix; **recommended, feasible**)
Change only preprocessing + vocabulary, not the method:
* Vocabulary per field grows only from records already *trained on*: V_j^{(e)} = values in D_1 ∪ … ∪ D_e, plus an UNK
  index. At scoring time in E_{e+1}, values ∉ V_j^{(e)} map to UNK (input embedding and target class).
  Implementation trick that keeps tensor shapes fixed: build the full table once, then at each experience remap codes
  through a lookup `code → code if seen else UNK`.
* To make p(UNK | x_{−j}) a learned novelty rate, apply **rare-value dropout** in training: with q = 0.01, or for values
  of count ≤ 2 in D_{≤e}, replace the target and token by UNK. Loss unchanged:
  ℓ_j = −log p_θ(ĉ_j | x̃),  ĉ_j = UNK w.p. q else c_j.
* Chicago cap: top-K by **E1 (or running) counts only**, no label-keep rule.
* Amount: ũ = (log1p(u) − med_E1)/IQR_E1, clipped; score its term as a Gaussian NLL with a learned per-field variance,
  ℓ_num = (û−ũ)²/(2σ²) + log σ, so it is on the same nats scale as categorical surprisal.
Falsification: run Ours+EWC, EWC+replay and periodic retraining (3 seeds each, Phil + Chicago). If AUPRC of every
method drops by more than its seed std and the *ranking* of methods changes, the reported comparison depended on the
leakage; if AUPRC changes by < 1 seed std, the leakage was benign and the report needs only a sentence. Separately
report global vs local anomaly AUPRC (globals are the ones exposed to the leak).
Cost: preprocessing change ~2–3 h of coding/tests; ≈ 1.5 h wall clock for 3 seeds × 2 cities × 3 methods with 4 parallel
runs (JEL omitted). **Feasible in the window** if prioritised; at minimum the Chicago label-keep rule should be
disclosed in the report as a limitation.

### P2 — Calibrated, contamination-robust objective and score (**P2a feasible post hoc; P2b future work**)
**P2a (no retraining, minutes):** per-field standardised surprisal against the training reference,
  s̃(x) = Σ_j (ℓ_j(x) − μ_j^{(e)}) / σ_j^{(e)}   or rank form  s̃(x) = Σ_j −log(1 − F̂_j^{(e)}(ℓ_j(x))),
with μ_j, σ_j (or the empirical CDF F̂_j) computed on the buffer/previous experience. Removes cardinality dominance and the
amount-field invisibility. Saved checkpoints exist (`results/final/versions/*_v{e}.pt`), so per-field scores can be
recomputed for E_e with model v_{e−1} without training.
Falsification: E5–E10 AUPRC / AV@80 on seeds 0–2 with Ours+EWC checkpoints; reject if gain < seed std on both cities.
Caveat: versions folder may store only accepted versions; verify the version-to-experience mapping first.

**P2b (future work): soft LOE for the masked model.** Per-record masked loss ℓ_i(θ) = Σ_j m_ij ℓ_ij / Σ_j m_ij, anomaly
loss L_a,i = −Σ_j m_ij log(1 − p_θ(c_ij | x̃_i)) / Σ_j m_ij (the NTL/ICL form in Qiu et al.), and per mini-batch
  min_θ min_{y∈{0,½}^B, Σy = ½αB}  Σ_i (1−y_i) ℓ_i(θ) + y_i L_a,i(θ),
with α ≈ 0.005 (≈ 2× the 0.2% injection rate); y_i = ½ for the top-αB records by ℓ_i − L_a,i. Trimmed (ITLM / "Refine")
is the special case L_a ≡ 0. Expected effect is small here because anomalies are scored before training and do not
recur (§2.2); the risk is that trimming rare-but-normal new vendors raises their future surprisal (more false alerts).
Falsification: AUPRC gain < seed std vs Ours+EWC, or AV@80 worsens. Cost ≈ one 5-seed pass per city (1.5–2 h)
plus coding; **not a priority** given the evidence that contamination is a weak lever in this benchmark.

### Also worth stating (no runs needed)
* Optimizer reset + 30 fixed epochs is a plasticity knob that EWC is (expensively) compensating; a cheap
  future-work test is persistent Adam state or early stopping with patience 3 (code path exists), compared with EWC on
  rollback count and AUPRC.
* EWC Fisher is the batch-mean empirical Fisher with decay 1 — describe it as such in the report; do not call it "the
  Fisher information".
