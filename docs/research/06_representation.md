# 06 — Representation and self-supervised objective (Research Agent 6)

Scope: M1 (`src/controltower/models/masked.py`), scoring (`src/controltower/scoring.py`), `configs/train.yaml`,
data encoding (`src/controltower/data/payments.py`). Read-only; all numbers below marked **[diag]** come from short
post-hoc scripts on existing artefacts (`results/final/scores/*.npz`, `results/final/versions/*.pt`,
`data/processed/*_seed0.npz`) and are **diagnostics on contaminated seeds 0–4, not results**. Scripts:
`scratchpad/research/a06_*.py`.

## 1. What the representation actually does (verified in code and checkpoints)

| Element | Implementation | Consequence |
|---|---|---|
| Categorical fields | `nn.Embedding(card, 16)` per field; vocab built over the **whole** dataset incl. injected anomalies (`encode`) | every future/unseen value already has an embedding row from E1 |
| Unseen values | never get a data gradient; Adam's *coupled* L2 (`weight_decay=1e-5` in `torch.optim.Adam`) gives a constant-sign gradient that Adam normalises to ≈lr steps toward 0 | **[diag]** checkpoint `philadelphia_full_s0_v6.pt`: mean embedding norm of values not seen in E2–E6 = 0.0004 (vendor), 0.0000 (contract, fm) vs 0.6–1.4 for seen values. Unseen categories are therefore an *accidental shared zero "UNK" token* — workable, but undocumented and different from the learned [MASK] token |
| Output for unseen values | logits of never-targeted classes are pushed down by softmax CE | −log p(unseen) ≈ 11–13 nats in the 3.6k-class vendor head, only ≈3–5 nats in small heads (fm, char_, doc_ref) **[diag]** |
| Numerical field (amount) | `x·w + b` token; min-max scaled over the **whole** dataset (normal median 8e-4, q99.9 0.056, max 1.0 on Philadelphia); squared error | squared error on [0,1] is at most ~1 and is ~0 for almost everything: **[diag]** mean per-field surprisal at E10, Philadelphia seed 0: amount = 0.05 for global anomalies vs 0.00 for normals, compared with 12.6 (vendor) and 5.5 (contract) |
| Score | leave-one-field-out surprisal summed over 8 fields (Phil) / 7 (Chicago) | each record needs F forward passes; vendor and contract are near-functionally dependent, so a new vendor that comes with a new contract is counted twice |
| Training objective | Bernoulli(ρ=0.3) masking, CE + SE on masked fields only | train mask (~2.4 of 8 hidden) ≠ score mask (exactly 1 hidden) |

Capacity (16-d embeddings, 256-128-32 MLP) is **not** the binding constraint: normal records score ≈4–6 nats in total and
local anomalies (all values common, combinations wrong) are already well separated (local-only AP ≈0.76–0.83 on
Philadelphia). The weak point is the **global** anomalies.

### 1.1 Where detection fails: global anomalies look like "new vendor + new contract" normals **[diag]**

Per-type AP (mean over E5–E10, seeds 0–2; each type vs all normals) from the saved final scores:

| Run | Phil global AP | Phil local AP | Chic global AP | Chic local AP |
|---|---|---|---|---|
| ours ρ=0.15 | 0.31 | 0.83 | 0.51 | 0.88 |
| ours ρ=0.3 (ref) | 0.27 | 0.76 | 0.68 | 0.88 |
| ours ρ=0.5 | 0.44 | 0.80 | 0.67 | 0.88 |
| ours + EWC | 0.58 | 0.72 | 0.79 | 0.90 |
| JEL | 0.50 | 0.82 | 0.85 | 0.97 |

Global anomalies = vendor replaced by a never-seen value + one other categorical field replaced by a never-seen value
+ amount set to 2–5× the 99.9th percentile. Real data also contain never-seen values every experience: **[diag]** in
E5 on Philadelphia, 3.5% of normal records carry ≥1 value not seen in E2–E4 (vendor 2.7%, contract 1.2%), 0.4% carry ≥2
(≈35 records vs 10 global anomalies). The normal top-1% at E10 is dominated by exactly these records (mean
vendor surprisal 11.4, contract 11.4). Global anomalies score 15–45 total; normals with ≥2 novel fields score a median
of 20–30. So the model ranks *novelty*, and novelty is not what distinguishes the injected global anomalies from
legitimately new vendors — the extreme **amount** is, and the score ignores it (§1 table).

Caveat: the "novelty relative to E2…" counts ignore E1 (its index is not saved), so they slightly overstate novelty.

## 2. Mechanistic reading of the mask-ratio ablation (ρ=0.5: Phil AUPRC 0.61→0.71)

Facts that any explanation must fit:
1. The effect is **non-monotone**: ρ=0.15 → 0.67, 0.3 → 0.61, 0.5 → 0.71 (sd 0.03–0.06, n=3), and **absent on Chicago**
   (0.74 / 0.82 / 0.82).
2. **[diag]** The gain is almost entirely on **global** anomalies (Phil global AP 0.27→0.44; local 0.76→0.80). Median
   global-anomaly score rises with ρ on both cities (Phil 28.4→34.4; Chicago 29.1→35.9→43.8) while normals with 0 or 1
   novel value hardly move (4.3→4.5; 14.9→16.1).
3. All three variants roll back 4–4.7 of 9 updates, so the model scoring E7–E10 is often the same old version
   (e.g. seed 0: v6 for both ρ=0.3 and ρ=0.5). Per-field E10 surprisal of that v6 checkpoint is nearly identical across ρ
   (global sum 33.0 vs 32.7) — **[diag]** — so the gain sits in the earlier experiences, i.e. in which checkpoints the
   canary happened to accept.

Mechanism (hypothesis, consistent with 1–3): global anomalies sit on a **knife edge** next to the "new vendor + new
contract" normals, because both are ranked by the same unseen-class surprisal (~11–13 nats per novel high-cardinality
field). Their only systematic extra signal is a second novel value in a *low*-cardinality field (+3–5 nats) and the
out-of-range amount *token* in the encoder input (amount enters as `0.2·w` instead of `0.001·w`; its own SE term is
~0). A higher ρ hides each field more often during training, so the encoder must integrate evidence from all visible
tokens rather than one strong partner (contract→vendor); an out-of-range context token (zero-embedded unseen value, or
the 200×-scaled amount token) then perturbs predictions of *more* neighbouring fields, adding a few nats spread across
the other 6–7 terms for records with several abnormal inputs. A few nats is enough to move 10 records across ≈30
competitors, so AP swings by ±0.15 per experience — and with rollbacks choosing between checkpoints, the AUPRC of a run
is dominated by this lottery. Chicago global anomalies already clear the competitors (AP 0.68 at ρ=0.3), so there is
no edge to tip.

What it predicts (falsifiable):
- (P-a) If the amount signal is given a proper likelihood (Proposal 1), the ρ effect on Philadelphia shrinks to within
  seed noise (|Δ AUPRC(ρ=0.5 − ρ=0.3)| < 0.03), because global anomalies leave the knife edge.
- (P-b) With rollback disabled or with EWC (which removes most rollbacks), the ρ=0.5 gain on Philadelphia is smaller
  than 0.10 and not significant over 5 fresh seeds.
- (P-c) Neighbour-field surprisal (sum excluding the novel fields) of global anomalies should rise with ρ while that of
  normals with one novel vendor should not. Testable from checkpoints with `field_scores` in minutes.
The non-monotonicity (ρ=0.15 also better than 0.3) is not explained by this mechanism and is most simply read as noise
around ρ=0.3; the honest statement for the report is "ρ is not robustly tuned; the 3-seed differences are within the
rollback-induced variance".

## 3. Literature (verified; published settings differ from ours)

| Work | Verified reference | Idea | Published setting / results (theirs, not ours) |
|---|---|---|---|
| GOAD | Bergman & Hoshen, *Classification-Based Anomaly Detection for General Data*, ICLR 2020, arXiv:2005.02359 | classify random affine transformations; score = transformation-classification likelihood | 4 tabular sets (Arrhythmia, Thyroid, KDD, KDDRev), train on 50% of normals, F1 at threshold = #anomalies: 52.0 / 74.5 / 98.4 / 98.9; FB-AE 51.5 / 75.0 / 92.7 / 95.9 |
| NeuTraL AD | Qiu, Pfrommer, Kloft, Mandt, Rudolph, *Neural Transformation Learning for Deep Anomaly Detection Beyond Images*, ICML 2021 (PMLR 139, pp. 8703–8714), arXiv:2103.16440 | learned transformations + deterministic contrastive loss | time series + medical/cyber tabular; one-class setting |
| Internal Contrastive Learning | Shenkar & Wolf, *Anomaly Detection for Tabular Data with Internal Contrastive Learning*, ICLR 2022 | contrast each feature window with the rest of the same sample; score = contrastive loss | full tables not retrieved (OpenReview blocked); as re-reported by Thimonier et al. under the same 50%-normal protocol: mean F1 67.2 over their 31 datasets |
| NPT-AD | Thimonier, Popineau, Rimmel, Doan, *Beyond Individual Input for Deep Anomaly Detection on Tabular Data*, ICML 2024 (PMLR 235), arXiv:2305.15121 | masked-feature reconstruction with a Non-Parametric Transformer attending to the training set; **score = mean reconstruction loss over a deterministic bank of all masks of size 1…r** (r=1–4); training p_mask 0.15 default (0.10–0.25 tuned per dataset); categorical one-hot + CE, numeric SE | 31 ODDS/ADBench sets, 50% normals for training, 20 runs: mean F1 68.8 (ICL 67.2, KNN 65.8, IF 52.6, GOAD 51.0, NeuTraL 50.8); ablation F1/AUROC: vanilla Transformer 57.4/83.0 vs NPT-AD 68.8/89.8; expensive (4–8 V100s); F1 drops sharply beyond ~2% training contamination (synthetic) |
| MCM | Yin, Qiao, Zhou, Wang, Yang, *MCM: Masked Cell Modeling for Anomaly Detection in Tabular Data*, ICLR 2024 | learned (not random) masks + diversity loss; ensemble of masks at scoring | claims SOTA on tabular AD benchmarks (numbers not extracted here) |
| SCARF | Bahri, Jiang, Tay, Metzler, ICLR 2022, arXiv:2106.15147 | contrastive pre-training with random feature corruption (values from marginals) | evaluated on 69 OpenML-CC18 *classification* sets; **not** an AD method |
| VIME | Yoon, Zhang, Jordon, van der Schaar, NeurIPS 2020 | mask estimation + value imputation pretext tasks, corruption from marginals | representation learning for (semi-)supervised classification; **not** an AD method |
| ADBench | Han, Hu, Huang, Jiang, Zhao, NeurIPS 2022 Datasets & Benchmarks, arXiv:2206.09426 | 30 algorithms × 57 datasets | no unsupervised method statistically better than the others; with 1% labelled anomalies most semi-supervised methods beat the best unsupervised one |

Denoising AEs / VAEs: generic reconstruction baselines; ADBench includes them; no tabular-categorical result that would
change the conclusions here was verified, so none is cited as evidence.

Takeaways relevant to us: (i) our M1 is in the NPT-AD/MCM family minus sample-sample attention; (ii) both NPT-AD and MCM
score with **many masks**, not the single leave-one-out mask we use; (iii) published gains of contrastive/transformation
methods over masked reconstruction are small (≈1–2 F1 points average) and on numeric single-table benchmarks with clean
training data — not evidence they would help on a categorical, drifting stream; (iv) none of these papers handles
unseen categorical values or continual updates.

## 4. Proposals (hypotheses, not results)

### Proposal 1 (recommended): give the amount a likelihood in the same units as the categorical fields

Replace the SE head for each numerical field by a categorical head over B log-spaced bins plus an overflow bin, fitted on
E1 only (fix the min-max leak: currently `encode` scales with the max over all data including injected anomalies):
  u = log10(amount + c);  edges from E1: B=64 equal-width bins on [min_E1(u), max_E1(u)], plus "above max_E1" and
  "below min_E1" bins.
  s_amount(x) = −log p_θ(bin(u) | x_{−amount})   (CE, same as any categorical field).
Total score stays Σ_j −log p(x_j | x_{−j}) — every term in nats, so no weighting hyper-parameter. Conditional (on vendor,
account, department) rather than marginal, so it also flags "normal amount for the city, abnormal for this vendor".

Zero-training diagnostic **[diag]** (marginal version: λ·(−log p̂_hist(bin)) with p̂ from prior experiences' records,
added to the saved final scores, 64 log bins, λ=1 = equal weight in nats, mean AP over E5–E10, seeds 0–4):

| Run | Phil AUPRC λ=0 → λ=1 | Phil global AP | Chic AUPRC λ=0 → λ=1 | Chic global AP |
|---|---|---|---|---|
| ours | 0.62 → 0.71 | 0.30 → 0.52 | 0.79 → 0.85 | 0.62 → 0.76 |
| ours + EWC | 0.72 → 0.78 | 0.60 → 0.78 | 0.89 → 0.93 | 0.82 → 0.91 |
| JEL | 0.78 → 0.84 | 0.54 → 0.76 | 0.94 → 0.98 | 0.83 → 0.97 |

Honest caveats: (a) this directly exploits the injection recipe (amount ×2–5 of q99.9) — any amount-aware score will
win; it does *not* change the ranking between methods (all gain similarly), so it does not rescue the hypothesis
against periodic retraining; (b) seeds 0–4 are contaminated; λ=1 was fixed a priori by the "same units" argument, but
λ=2 looked better, which must not be reported as tuned; (c) in real audit data many legitimate large payments exist.
For the report, the defensible claim is a *representation defect*: "the numerical field contributes <0.1 nats, so the
score was blind to amount".

Cost: one extra 66-way head; training/scoring cost unchanged. One 5-seed × 2-city pass of the `full` variant ≈ 1–1.5 h.
Falsification (fresh seeds 5–9, in-model conditional version, no other change): reject if Phil global AP does not rise
by ≥0.15 over the ρ=0.3 reference, or if local AP drops by >0.05, or if the normal q99 score rises by >10%
(more false alerts from legitimately large payments). Also check (P-a): ρ=0.5 vs 0.3 difference should vanish.

### Proposal 2 (cheap, no training): check P-c from checkpoints, and state the ρ result as not robust
Compute per-field surprisal with the saved checkpoints for ρ∈{0.15,0.3,0.5} on E5–E10 and compare the
*neighbour-field* surprisal of global anomalies with that of normals that have one novel vendor. If it rises with ρ only
for the anomalies, the mechanism in §2 holds; if not, the report says the ρ effect is rollback noise. Cost: minutes.

### Proposal 2b (tested and rejected): multi-mask surprisal matched to the training mask

Score = Σ_j mean_{k: j∈M_k} ℓ_j(x | x_{−M_k}),  M_k ~ Bernoulli(ρ_train)^F, K=16 masks (fallback to leave-one-out for
fields never masked). This is the NPT-AD/MCM scoring idea (deterministic mask bank / learned masks) in its cheapest
random form; it removes the train/score mismatch (train hides ~ρF fields, score hides 1) and, for a record with
several abnormal fields, scores each field also in contexts where the *other* abnormal fields are hidden, so one
abnormal value cannot "explain away" another. Cost: K=16 vs F=8 forward passes per record (2× scoring time), no
retraining — testable on the saved checkpoints.

**[diag]** on saved checkpoints (Philadelphia, `full`, seeds 0–2, E6/E8/E10, raw field surprisal, no feedback
re-ranking, 9 experience×seed cases, script `a06_multimask.py`, ~7 min): single leave-one-out AP **0.601**; multi-mask
K=16 at ρ=0.3 **0.584** (worse in 7 of 9 cases, Δ from −0.063 to +0.046); multi-mask at ρ=0.5 **0.569**.

Pre-registered falsification criterion was "≥0.03 above single-mask AP on the same checkpoints"; it **fails** on
Philadelphia. Reading: with masks of ~2.4 fields, a novel value is often hidden together with its strongest partner
(vendor + contract), so its surprisal is diluted by low-context, high-entropy predictions that normals also get. The
published multi-mask gains (NPT-AD, MCM) are on numeric benchmarks without the unseen-category problem. **Proposal 2
is dropped** (not run on Chicago; not worth the budget). It is listed only so the director knows it was checked.

### Not recommended now
- Bigger embeddings / deeper MLP / transformer (NPT-AD): capacity is not the bottleneck (§1); NPT-AD needed GPUs.
- Contrastive objectives (ICL, NeuTraL, SCARF-style): different score semantics, lose per-field reason codes used by M4,
  published average gains are small and on clean numeric benchmarks. Future work.
- An explicit learned UNK row instead of the accidental zero vector: cleaner, but the current zero vector already acts
  as a shared UNK; document it rather than change it (one sentence in §3 of the report).

## 5. Report-ready statements
1. "Unseen category values map to an all-zero embedding (an effect of L2 weight decay on rows that never receive data
   gradients) and are scored through −log p of a never-observed class."
2. "The amount enters the score through a squared error on a min-max scale and contributes <0.1 nats on average; the
   score is effectively blind to amount. Global anomalies are therefore ranked by category novelty, which they share
   with legitimately new vendors."
3. "The mask-ratio ablation is non-monotone and within the variance created by canary rollbacks; we do not claim a
   tuned ρ."
