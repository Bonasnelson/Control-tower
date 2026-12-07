# Research agent 17: mathematical continual-learning methods for Control Tower

Scope: why the persistent AdamW optimizer (O1, no decay on embeddings) destroys local-anomaly detection while the training loss is unchanged, and which principled continual-learning methods could recover the "fresh model" advantage of periodic retraining. No repo file was edited. No training was run. The only computation was read-only scoring of saved models (`results/clean_test/versions/*.pt`, `results/clean_test/scores/*.npz`) with scripts in the scratchpad:

- `<scratchpad>/research/diag17.py`: score decomposition with no model, about 1 min per city.
- `<scratchpad>/research/diag17b.py`: zeroes the embedding rows that never moved from their initial values.
- `<scratchpad>/research/diag17c.py`: post-hoc zeroing of rare-value rows, plus temperature scaling.

---

## Part 1: Why O1 hurts local anomalies while the loss stays the same

### 1.1 The mechanism: Adam with coupled L2 shrinks embeddings according to how often a value occurs. AdamW without embedding decay does not.

Week 1-4 optimizer (`train_experience`, `torch.optim.Adam(..., weight_decay=1e-5)`): the decay is added to the gradient *before* Adam normalises it:

g_t = ∇L(θ) + w·θ,  m_t = β1 m + (1-β1) g_t,  v_t = β2 v + (1-β2) g_t²,  θ ← θ − η · m̂_t / (√v̂_t + ε).

Take an embedding row whose value does not occur in the batch. Its data gradient is exactly 0, so g_t = w·θ, and the step size becomes

Δθ = −η · wθ / (w|θ| + ε) ≈ −η · sign(θ)   (because w|θ| ≈ 1e-5 · 0.7 ≫ ε = 1e-8).

So the row moves toward 0 by a constant **η = 1e-3 per step**, and the size of w does not matter. One experience has about (9k + 2k replay)/256 × 30 ≈ 1,300 steps. N(0,1) initial coordinates (|θ| ≈ 0.7) therefore reach 0 within the **first** experience. A value that appears only a few times gets a short burst of data gradient, after which the sign-pull wins again. A frequent value's data gradient dominates w·θ, so the row is barely affected. The result is shrinkage that depends on how much evidence each value has:

- rare or never-seen values collapse to the point near 0;
- the network trains on many rare values that sit near 0, so it learns that "near 0 = uninformative value" and falls back to near-marginal predictions for the other fields.

This works like an implicit [UNK] token. Loshchilov & Hutter (2019) show that L2 and weight decay are *not* equivalent under Adam. Here the coupled form, usually considered the "wrong" one, happens to be the useful one.

O1 (`make_persistent_optimizer`): AdamW, with decay 0 on `embeddings.*`, and decoupled decay η·w·θ = 1e-8·θ per step on everything else. That decay is negligible: about 1.3e-5 relative shrink per experience. Consequences:

- a value never seen in training keeps its random N(0, I₁₆) row, with norm ≈ √16 = 4;
- trained frequent values also end up with norm ≈ 4, so the encoder cannot tell a novel value from a confidently known one;
- the masked conditionals p(x_j | x_−j) of the *other* fields are computed as if the record contained some arbitrary known value, so they are confidently wrong;
- the record score Σ_j −log p(x_j | x_−j) blows up on **normal records that carry one new vendor or value**.

### 1.2 Evidence from the saved models (Philadelphia, seed 10, model v10)

| Arm | Median embedding row norm, 7 fields | Share of rows with norm < 0.1 | Categorical-head row norms (median) |
|---|---|---|---|
| Periodic (Adam + L2) | 0.0-3.1 (large tables 0.37-1.04) | 8-55 % | 0.7-1.7 |
| FT + replay (Adam + L2) | 0.00-2.7 | 39-77 % | 0.9-1.9 |
| FT + replay, O1 | 3.1-4.2 | **0 %** | **2.0-6.0** |
| Ours v2 (O1) | 3.6-4.1 | **0 %** | 1.0-3.1 |

Score decomposition over E5-E10, 3 seeds per city (`diag17.py`). "Novel normal" means a normal record containing a value not seen in E2..E_{e−1}; these are only 2.4 % (Philadelphia) and 1.2 % (Chicago) of normal records.

| Arm (Phil.) | Local AP | Local AP without novel normals | Median score, novel / other normals | P(novel normal > median local anomaly) |
|---|---|---|---|---|
| Periodic | 0.752 | 0.842 | 4.1× | 0.002 |
| FT + replay | 0.678 | 0.712 | 4.3× | 0.003 |
| FT + replay, O1 | **0.233** | **0.718** | 6.6× | **0.164** |
| EWC + replay | 0.592 | 0.674 | 3.6× | 0.014 |
| EWC + replay, O1 | **0.131** | **0.620** | 5.9× | **0.388** |
| System + EWC (F) | 0.686 | 0.745 | 3.0× | 0.004 |
| Ours v2 (O1) | **0.124** | **0.666** | 6.0× | **0.378** |

Chicago follows the same pattern. Removing the novel normals moves local AP from 0.450 to 0.732 for RO, from 0.394 to 0.613 for EO, and from 0.389 to 0.636 for V2. For periodic it moves only from 0.834 to 0.889.

**Conclusion.** The O1 collapse is almost entirely explained by about 1-2 % of normal records that contain a value the model has not yet trained on. Ten local anomalies per ~9k records need only ~30-90 such false positives above them for AP to collapse. Global AP does *not* drop: global anomalies carry two never-seen values *plus* extreme amounts, so they still sit at the very top. The training loss does not move because it is computed only on values that are being trained. The damage appears only on first contact, which is exactly what predict-then-learn scoring measures.

### 1.3 Secondary factors (real, but not the main cause)

- **Logit scale and overconfidence.** O1 categorical heads have 3-5× larger row norms, so their logits have larger scale and the conditional predictions are sharper. This amplifies every wrong conditional. Coupled L2 restrained head rows of rarely predicted classes; decoupled 1e-5 does not. Post-hoc temperature scaling does **not** fix local AP (see 1.4), so overconfidence is an amplifier, not the cause.
- **Carried Adam state.** β2 = 0.999 gives a memory of ~1,000 steps, which is less than one experience, so carried second moments are mostly gone after the first ~1,000 steps of the next experience. Fresh Adam also has a small "restart shake": in the first bias-corrected steps the update is ≈ η·sign(g) for every coordinate. That injects a little plasticity, as in shrink-and-perturb. Lyle et al. (2023) report that resetting optimizer state alone did not fix plasticity loss in their settings (reported second-hand, unverified). Treat this as a minor effect.
- **Stale momentum on vanished departments.** Under persistent Adam, rows whose departments disappear keep moving for ~10 steps on decaying m. This is negligible.

### 1.4 Post-hoc fixes on saved models (`diag17b.py`, `diag17c.py`, Philadelphia seeds 10-11)

| Arm | Change at scoring time | AUPRC | Local AP | Global AP |
|---|---|---|---|---|
| RO | none | 0.422 | 0.248 | 0.388 |
| RO | zero rows of values seen < 20 times | 0.497 | 0.358 | 0.432 |
| RO | temperature T = 4 on heads | 0.527 | 0.214 | 0.631 |
| RO | zero rows of values seen < 20 times + T = 3 | 0.535 | 0.313 | 0.574 |
| R (Adam + L2) | T = 2 | 0.570 | 0.717 | 0.230 |
| EO | zero rows of values seen < 20 times | 0.512 | 0.153 | 0.706 |

The re-scored originals reproduce the stored npz AUPRC exactly (0.379 for RO seed 10). Zeroing the rows after the fact helps only partly: the O1 network never learned what to do with a near-0 token, so the fix must be made **during training**, which is proposal 1. Temperature trades local AP against global AP and does not solve the problem.

### 1.5 Cheap confirmation diagnostics (no training)

1. **Row-norm histogram against value count**, as in the table above. Expect bimodal norms (0 or ~4) for Adam + L2 and unimodal ~4 for O1. Runtime ~10 s.
2. **Novel-normal decomposition** (`diag17.py`). Already run on 3 seeds per city. Running it on all 8 seeds is a 3-minute job and gives a paper-ready table.
3. **Probe for the implicit [UNK] behaviour.** On the saved models, take normal records and set one field to an unseen id. Measure the summed surprisal of the *other* fields, Σ_{k≠j} −log p(x_k | x_−k). Expect ≈ 0 change for Adam + L2 and a large increase for O1.

---

## Part 2: Ranked proposals

The numbers to beat are periodic 0.740 / 0.689 (Phil. / Chic.) and system + EWC (F) 0.733 / 0.728. Even after novel normals are removed, continual arms trail periodic on local AP: best F gives 0.745 / 0.797 against periodic 0.842 / 0.889. So two separate gaps exist:

- (a) handling of novel values, which is what O1 broke;
- (b) a residual warm-start or stale-conditional gap, which is what Ash & Adams (2020) describe.

### Rank 1: Explicit rare-value prior: a learned [UNK] token, plus shrinkage that depends on value frequency (fixes gap a; it is the cause)

**Formula.** For field j with value v and running training count n_v:

- Training ("value dropout"): with probability p_unk (≈ 0.02-0.05), and always when n_v < k (k ≈ 3-5), replace the embedding e_v by a learned per-field token u_j.
- Scoring: use u_j whenever n_v < k, including n_v = 0. The field's *own* head still scores the true value, so global anomalies keep their high self-surprisal.
- Equivalent Bayesian reading: posterior mean of e_v with a Gaussian prior centred on u_j has precision proportional to n_v. Hence e_v^eff = (n_v e_v + τ u_j) / (n_v + τ), with τ ≈ 5. This is the frequency-adaptive shrinkage that Adam + L2 did by accident, made explicit.
- Minimal alternative that keeps the O1 optimizer: zero-initialise or small-initialise the embeddings (N(0, 0.01²)) and add coupled L2 for the embedding group only (`p.grad.add_(w * p)` before `opt.step()`). This reproduces the sign-pull of §1.1.

**Why it should help.** It removes the 16-39 % rate at which novel normals outrank local anomalies (§1.2). The expected recovery is local AP of 0.62-0.72 for the O1 arms, the "without novel normals" column. It may also add a few points to the Adam arms: periodic itself gains 0.752 → 0.842 when novel normals are removed. It also makes the system independent of the optimizer choice.

**Cost.** Training cost unchanged, apart from a count vector per field. One full run takes ~20-40 min.

**Risk.**
- If p_unk is too high, conditionals become marginal-like and local AP falls.
- Global anomalies are unaffected through their own field, but their contribution through other fields becomes smaller. Check global AP.

**Implementation.**
- `models/masked.py`: add `self.unk = nn.Parameter(torch.zeros(n_cat, d_embed))` and a `rare: list[Tensor]` buffer of per-field count tensors. In `tokens()`, use `torch.where(is_rare[:, j, None], self.unk[j], emb(cat[:, j]))`. Add random UNK substitution in `loss()`. About 20 lines.
- `training/loop.py`: update counts in `train_experience`. About 5 lines.
- Option: `make_persistent_optimizer`, coupled L2 hook for embeddings. About 5 lines.

### Rank 2: Function-space regularisation (LwF / DER-style distillation of the field conditionals) in place of, or alongside, parameter-space EWC (targets gap b)

**Formula.** Freeze the old model θ_old at the start of experience e. Then

L = L_mask(θ; D_e ∪ B) + α · E_{x∈B ∪ D_e} Σ_{j∈M} KL( softmax(z_j^old(x)/T) ‖ softmax(z_j^θ(x)/T) ) · T²,

with α ≈ 1 and T ≈ 2. M is the random mask, and the same mask goes to both models. DER (Buzzega et al. 2020) stores the old logits in the buffer instead of keeping θ_old.

**Why it should help.**
- EWC fixes *parameters*, including O1's random novel rows (F = 0 there, so it neither helps nor hurts) and the inflated head scales. EO local AP (0.128) is even worse than RO (0.229).
- Distillation fixes *predictions* on kept data and leaves parameters free to move. Old conditionals of surviving departments are preserved, and vanished departments are not over-protected.
- It enables the strongest variant: **re-initialise a fresh student every K = 3 experiences and distil from the continual teacher on the buffer plus the new experience**. That is periodic retraining's fresh-model advantage at buffer-sized data cost.

**Cost.** One extra forward pass of the teacher per batch, about +40-60 % training time (~30-55 min per run). The fresh-student variant adds no extra epochs.

**Risk.**
- The teacher passes on its own errors, including any novel-value pathology, so combine it with Rank 1.
- α must be tuned, ideally on Week-4 seeds and not on clean seeds.

**Implementation.**
- `training/strategies.py`: new class `Distill` exposing `extra_loss(model, cat, num, mask)`. `TrainHooks.extra_loss` currently receives only the model, so the hook signature needs extending to batch-aware. About 40 lines.
- `scripts/run_pipeline.py`: `strategy.distill` flag. About 10 lines.

### Rank 3: Shrink-and-perturb, plus an optimizer reset at each experience boundary (Ash & Adams 2020) (targets gap b; cheap)

**Formula.** Before training on E_e:

θ ← λ θ + γ θ₀',  θ₀' ~ fresh initialisation, with λ ∈ [0.3, 0.8] and γ ∈ [0.01, 0.1].

Reset the Adam state. Apply the rule to encoder, decoder and heads. For embeddings, either skip it or apply λ only, because the per-row noise would undo Rank 1.

**Why it should help.**
- Ash & Adams show that warm-started networks reach the same training loss but generalise worse than fresh ones. That is the pattern here: equal loss, worse local AP.
- Shrinking toward 0 also reduces logit scale (head norms 2-6 under O1), which counters overconfidence.
- Perturbing restores gradient diversity, as in the plasticity-loss work of Dohare et al. (2024).

**Cost.** Free: one operation per experience. A run costs the same as now; if λ is small, more epochs may be needed.

**Risk.**
- It conflicts with the EWC anchor. Compute the Fisher and anchor *before* the shrink, and expect the EWC penalty to pull the weights back at the start (large loss spike). Alternatively, set the anchor to the shrunk weights.
- It may increase forgetting of departments that are still active. Replay mitigates this.

**Implementation.** `training/loop.py`: `shrink_perturb(model, lam, gamma, seed)` called in `run_pipeline.run_seed` before `train_experience` when `strategy.shrink_perturb` is set. About 15 lines. Ash & Adams report that S&P does not fully close the gap in their experiments; it closes much of it.

### Rank 4: Correct the EWC statistics: a Laplace-consistent λ, Fisher decay γ < 1, and L2-Init as a plasticity term

**Formulas.**
- Online EWC (Schwarz et al. 2018): F̃_e = γ F̃_{e−1} + F_e, penalty (λ/2) Σ F̃ (θ − θ*_e)². The repo uses γ = 1, which accumulates rigidity for departments that are disappearing. Try γ ∈ {0.5, 0.7}.
- Fisher estimator. The repo squares the **mini-batch mean** gradient with B = 64, so E[ĝ²] ≈ F_sample / B + (E g)². Its λ = 1e4 is therefore ≈ 156 × per-sample Fisher. A Laplace posterior would use N ≈ 9.5k per experience. EWC is thus already ~60× weaker than the Bayesian prescription. Do **not** simply raise λ: stronger anchoring would cost plasticity. Report the corrected interpretation instead, and if needed tune λ_eff = λ / B on Week-4 seeds.
- Huszár (2018): with more than two tasks, the consistent penalty uses a single anchor at the latest MAP with summed precision. The repo already does this ("anchor = latest snapshot, Fishers summed"), so it is in the right form.
- L2-Init (Kumar et al., CoLLAs 2024): add (c/2)‖θ − θ₀‖² to the loss, with c ≈ 1e-4 to 1e-3, so parameters the loss does not need drift back toward initialisation. This is plasticity-preserving decay. Use θ₀ = 0 for embeddings, which equals Rank 1's shrinkage.

**Why it should help.** EWC with replay already gives the best continual Adam arm (F: 0.733 / 0.728). γ < 1 targets the vanishing-department setting directly. **Expected gain: small, 0-3 points.**

**Cost.** Free.

**Risk.**
- Low, but these are many knobs on only 8 clean seeds.
- All of them are post-hoc changes to a pre-registered test. Label them exploratory.

**Implementation.** `training/strategies.py`, `EWC.__init__(..., decay=1.0)` and one line in `after_experience`. About 5 lines. L2-Init is another `extra_loss` term (~10 lines).

### Rank 5: Ensembling and averaging: a score ensemble of continual and fresh models, and EMA

**Formulas.**
- Score ensemble: s(x) = ½[ z(s_cont(x)) + z(s_fresh(x)) ], with z = robust standardisation on the canary-good set, and s_fresh from the periodic model.
- EMA of weights within the continual run: θ̄ ← β θ̄ + (1−β) θ, with β = 0.999. Score with θ̄, following SWA (Izmailov et al. 2018).
- WiSE-FT interpolation (Wortsman et al. 2022): θ_α = (1−α) θ_old + α θ_new. This only works when both models come from the same initialisation, as in WiSE-FT, where the fine-tuned model starts from the zero-shot model. Interpolating with an *independently initialised* fresh model is not expected to work (linear-mode-connectivity argument, unverified for this model).

**Why it should help.**
- F and P make different errors: F has higher global AP (0.658 vs 0.547 in Phil.), P has higher local AP (0.755 vs 0.675). A rank-average of the two scores could beat both. This can be measured **with no training** from the existing `scores/*.npz` of `t_full_ewc` and `t_periodic`, which share indices.
- Interpolating between θ_{e−1} and θ_e (α ≈ 0.5) smooths the conditionals and reduces scale.

**Cost.**
- Score ensemble: free from saved scores, but in deployment it needs both pipelines, which doubles the cost.
- EMA: about +5 % memory and time.

**Risk.** The ensemble keeps periodic retraining, so it does not argue that continual learning *replaces* it. Present it as a hybrid.

**Implementation.** Analysis script only (~30 lines over the npz files). EMA: ~10 lines in `train_experience` (`torch.optim.swa_utils.AveragedModel`).

### Not recommended as primary fixes

- **Temperature scaling or label smoothing.** The measurement above shows that T raises global AP but lowers local AP; it is a rank trade, not a fix. Label smoothing (ε ≈ 0.05; Müller et al. 2019) caps the logit scale, so it could help against the 3-5× head growth. It is principled (it penalises over-confidence), but the evidence says over-confidence is an amplifier, not the cause. At most a cheap secondary ablation.
- **SI / MAS** (Zenke et al. 2017; Aljundi et al. 2018). They are other diagonal-importance schemes, mathematically of the same family as EWC. They would not touch either root cause (novel-value rows; warm-start gap), so they offer low expected value for the effort.

---

## Suggested order (fits the CPU budget)

1. Analysis only, about 5 min: run `diag17.py` on all 8 seeds, and compute the score ensemble F + P from the npz files.
2. Rank 1, the [UNK] prior, on RO and EO with O1 and on F (Adam). One run is about 30 min per seed. Run it on 2-3 *Week-4* seeds first, not clean seeds.
3. Rank 3 (S&P) and Rank 2 (distillation, with a fresh student every 3 experiences) on top of Rank 1.
4. Rank 4 knobs only if time is left.

---

## References

Each reference was confirmed by web search; venue details were checked as noted.

1. J. T. Ash, R. P. Adams. *On Warm-Starting Neural Network Training.* NeurIPS 2020. arXiv:1910.08475. https://arxiv.org/abs/1910.08475 (shrink-and-perturb).
2. I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization.* ICLR 2019. arXiv:1711.05101. https://arxiv.org/abs/1711.05101 (L2 and weight decay are not equivalent under Adam).
3. S. Dohare, J. F. Hernandez-Garcia, Q. Lan, P. Rahman, A. R. Mahmood, R. S. Sutton. *Loss of plasticity in deep continual learning.* Nature 632, 768-774 (2024). https://www.nature.com/articles/s41586-024-07711-7 (continual backprop).
4. S. Kumar, H. Marklund, B. Van Roy. *Maintaining Plasticity in Continual Learning via Regenerative Regularization.* CoLLAs 2024, PMLR 274. arXiv:2308.11958. https://arxiv.org/abs/2308.11958 (L2-Init).
5. C. Lyle et al. *Understanding Plasticity in Neural Networks.* ICML 2023, PMLR 202. https://proceedings.mlr.press/v202/lyle23b.html. The claim about optimizer-state reset comes from a secondary source and is **unverified**.
6. M. Wortsman et al. *Robust fine-tuning of zero-shot models* (WiSE-FT). CVPR 2022. arXiv:2109.01903. https://arxiv.org/abs/2109.01903
7. P. Izmailov, D. Podoprikhin, T. Garipov, D. Vetrov, A. G. Wilson. *Averaging Weights Leads to Wider Optima and Better Generalization* (SWA). UAI 2018. arXiv:1803.05407. https://arxiv.org/abs/1803.05407
8. Z. Li, D. Hoiem. *Learning without Forgetting.* ECCV 2016 / TPAMI 2017. arXiv:1606.09282. https://arxiv.org/abs/1606.09282
9. P. Buzzega, M. Boschini, A. Porrello, D. Abati, S. Calderara. *Dark Experience for General Continual Learning: a Strong, Simple Baseline.* NeurIPS 2020. arXiv:2004.07211. https://arxiv.org/abs/2004.07211
10. J. Kirkpatrick et al. *Overcoming catastrophic forgetting in neural networks.* PNAS 114(13):3521-3526, 2017. arXiv:1612.00796. https://arxiv.org/abs/1612.00796
11. J. Schwarz et al. *Progress & Compress: A scalable framework for continual learning.* ICML 2018, PMLR 80. arXiv:1805.06370. https://arxiv.org/abs/1805.06370 (online EWC with decay γ).
12. F. Huszár. *Note on the quadratic penalties in elastic weight consolidation.* PNAS 115(11):E2496-E2497, 2018. arXiv:1712.03847. https://arxiv.org/abs/1712.03847
13. F. Zenke, B. Poole, S. Ganguli. *Continual Learning Through Synaptic Intelligence.* ICML 2017. arXiv:1703.04200. https://arxiv.org/abs/1703.04200
14. R. Aljundi et al. *Memory Aware Synapses: Learning what (not) to forget.* arXiv:1711.09601. https://arxiv.org/abs/1711.09601. The venue (ECCV 2018) is **not confirmed** by my search.
15. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017, PMLR 70. arXiv:1706.04599. https://arxiv.org/abs/1706.04599
16. R. Müller, S. Kornblith, G. Hinton. *When does label smoothing help?* NeurIPS 2019. arXiv:1906.02629. https://arxiv.org/abs/1906.02629

The repo's own references (Gorishniy et al. 2021; Hemati et al. 2022) were not re-checked.
