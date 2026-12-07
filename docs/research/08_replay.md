# 08: Replay memory and data selection (Research Agent 8)

Scope: how much history each regime trains on, what the buffer ablations show (including the city-dependent effects), literature on memory selection (citations checked), and whether the 2,000-record memory is the binding limit. Read-only. Diagnostics were run from saved artefacts (`results/final/*.csv`, `results/final/scores/*.npz`) with scratch scripts in `...\scratchpad\research\a08\` (an.py, b.py, c.py, d.py). No training was run. **All project numbers below are this project's results** on seeds 0–2 unless stated. Those seeds are contaminated by repeated inspection, so every effect here is a hypothesis, not a confirmed result.

---

## 1. What the code does

`src/controltower/training/strategies.py::ReplayBuffer`, refreshed in `after_experience(model, idx)`, where `idx` is the **gated** set `keep` from `scripts/run_pipeline.py`:

| Rule | Update after experience e | Cost |
|---|---|---|
| `random` (default) | Reservoir sampling (Vitter's Algorithm R) over every gated record seen. Each record is in memory with probability M/n_seen. | negligible |
| `diversity` | Greedy k-center (farthest point) on current latent codes of buffer ∪ ≤5,000 random new candidates | O(M·|pool|·32). **Training time doubles: 30 vs 15 min per run** |
| `high_error` | Keep the M highest-surprisal records of buffer ∪ candidates (no labels) | one scoring pass |
| `filtered` | Drop the top 5% surprisal of buffer ∪ new, then reservoir on the rest | one scoring pass |

`loop.py::train_experience` concatenates `idx` with `replay_indices()` **every epoch** (30 epochs) and uses a fresh Adam per experience. Replayed records get the same per-sample weight as new records.

Side effects that make "buffer size" more than one variable:
- **Feedback.** Confirmed normals from M4 (≈550–610 by E10) are concatenated as extra replay.
- **Gate reference.** The drift gate's MMD reference is drawn from the buffer: `DriftGate(reference=buf.replay_indices)`, with `ref_size` 2000. Changing M changes the reference distribution and therefore the gate's decisions.
- **Rollback.** A rollback restores weights only. The buffer keeps what it learned from the rejected experience (`governance.py` docstring).
- **Reported size.** `buffer_mb` in the audit JSONs is M·(8·n_cat + 4·n_num) bytes: 60 B per record for Philadelphia (7 categorical + 1 numerical), 52 B for Chicago (6 + 1).

## 2. How much history each regime sees (Philadelphia / Chicago, seed 0)

Cumulative records before training on E_e (from `results/tables/stream.md`):

| after E_e | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Phil Σ | 9,000 | 18,610 | 28,000 | 37,120 | 46,200 | 55,200 | 62,829 | 68,909 | 74,639 | 79,098 |
| Chic Σ | 9,140 | 18,490 | 27,740 | 37,020 | 46,160 | 54,772 | 60,805 | 66,067 | 70,937 | 75,315 |

Records per training epoch, with the share of *past* history represented in brackets:

| Regime | E2 | E6 | E10 |
|---|---|---|---|
| Ours (n_e + 2,000 buffer + ≤600 confirmed normals) | ~11.6k (2,000/9,000 = 22% of past) | ~11.6k (2,000/46,200 = 4.3%) | ~7.1k (2,000/74,639 = **2.7%**) |
| Buffer 4,000 | – | 8.7% | 5.4% |
| Sliding window (fresh model, last 3) | 18.6k (100%) | 27.2k (3 of 6 experiences) | 16.3k (3 of 10) |
| Periodic (fresh model, all history at E1/E4/E7/E10) | – | stale (trained after E4 on 37k) | 79k (100%) |
| JEL (fresh model, all history every experience) | 18.6k | 55.2k | 79.1k (100%) |

Two weightings matter:
- **Within an epoch.** In ours, history makes up only 2,000/(n_e+2,600) ≈ 18–28% of the gradient signal. In JEL, history is (N_hist)/(N_hist+n_e) ≈ 83–94%.
- **Total compute.** This is the real cost axis. Training time: ours 16/13 min vs JEL 73/59 min.

**Storage is not the constraint.** All history is only **4.75 MB** for Philadelphia (79k × 60 B) and **3.9 MB** for Chicago (75k × 52 B), or about 1.4 / 1.2 MB with int16 codes (largest cardinality is 3,598). Elliptic all-history at 165 float32 features is about 134 MB. The 2,000-record memory is ~0.1 MB. A 40× larger store costs megabytes, so the real budget is gradient steps per experience, not RAM.

## 3. Buffer ablations: what the per-seed data actually say

Mean E5–E10 AUPRC per seed. Delta is paired with the same-seed reference (`full`); p is from a paired t-test with n = 3, df = 2.

| Variant | Phil Δ (s0, s1, s2) | mean | p | Chic Δ (s0, s1, s2) | mean | p |
|---|---|---|---|---|---|---|
| random 1,000 | −.013, +.045, +.035 | +0.022 | .34 | −.005, −.043, −.041 | −0.030 | .14 |
| random 4,000 | +.052, +.108, +.074 | **+0.078** | .04 | −.054, −.031, −.125 | −0.070 | .13 |
| diversity | +.039, +.094, +.075 | +0.069 | .05 | −.049, −.044, +.010 | −0.028 | .28 |
| high-error | +.047, +.063, +.081 | +0.064 | .02 | −.145, −.047, −.105 | **−0.099** | .07 |
| filtered | +.066, +.014, +.029 | +0.036 | .14 | −.161, .000, +.036 | −0.042 | .56 |

### Finding A: the "4,000 helps Philadelphia, hurts Chicago" pattern is mostly a reference artefact

Every buffer change helps Philadelphia and hurts Chicago, including making the buffer **smaller** (1,000). A capacity mechanism would be monotone in M, so it cannot explain this. The shared reference runs are the likely cause:
- **Chicago.** The `full` reference is 0.833 / 0.857 / 0.781 on seeds 0–2 (mean 0.824) but 0.726 / 0.748 on seeds 3–4. The 5-seed mean is 0.789.
- **Philadelphia.** Seeds 0–2 give 0.605, below seed 4 (0.678).

The 3-seed ablation reference was therefore a high draw for Chicago and a low draw for Philadelphia. Buffer 4,000 on Chicago (0.656–0.826) sits inside the reference's own 5-seed range (0.726–0.857). None of the Chicago deltas is significant even at p < 0.1, except high-error at p = .07. **Conclusion: the city dependence is not established. Report it as "within seed variance".**

### Finding B: when a Chicago run does degrade, rollback dynamics are the visible mechanism

Per-experience decisions (b.py; R = rollback):
- Chicago buf4000 s2 (the worst run, 0.656) had **0 rollbacks**. Its canary recall drifted 0.95 → 0.94 → 0.89 → 0.88 → 0.85 → 0.86. Each step stays inside δ = 0.05 of the last accepted version, so every update was accepted ("boiling frog"). Raw AUPRC at E8–E10 was 0.74–0.82, vs 0.92–0.97 for the same-seed reference, which rolled back 4 times.
- The rollback ablation shows Chicago is the city where rollback matters (no rollback: 0.71 vs 0.82). Philadelphia is unaffected (0.61 vs 0.61).
- **Hypothesis H-B:** buffer size (or any replay change) shifts the canary trajectory. A larger buffer gives smoother per-step updates, so fewer steps exceed δ and slow cumulative drift is accepted. This hurts only where rollback was doing useful work, i.e. Chicago. EWC removes almost all rollbacks (0.6 / 0.0 per run) and the degradation with them.
- **Test:** rerun buffer 2,000 vs 4,000 with rollback off, and with EWC on, on fresh seeds 5–9. If the Chicago penalty disappears under both, H-B holds. Also: compare the canary recall to the **E1 accepted version** (a cumulative criterion) instead of only the last accepted version.

### Finding C: high-error is the only rule with a consistent Chicago loss

High-error loses 0.05–0.15 on all three Chicago seeds.
- **Mechanism (H-C):** without labels, the highest-surprisal records include the injected anomalies that the gate let through. The rule also holds them **indefinitely**, because they stay high-surprisal until learned, and replays them for 30 epochs every experience. This is the contamination failure mode the `filtered` rule was designed against.
- It also explains why high-error helps Philadelphia: the false alarms there are rare-but-normal tail records, and holding them in memory teaches the tail.
- **Test (no training needed beyond 1 seed):** log the buffer's label composition per experience. Labels exist offline. Contamination should be highest for high-error and lowest for filtered. Correlate contamination with the per-experience AUPRC drop.

### Finding D (new diagnostic, c.py/d.py): the gap to JEL is mostly global anomalies, and that part is not a memory problem

AP is computed separately for global anomalies (unseen vendor + unseen field value + extreme amount) and local anomalies (cross-department combinations), each against all normals. Mean over E5–E10 and seeds 0–2, using the scores saved after feedback re-ranking:

| Run | Phil AP global | Phil AP local | Chic AP global | Chic AP local | Phil median rank global / local | Chic median rank global / local |
|---|---|---|---|---|---|---|
| ours (full) | 0.27 | 0.76 | 0.68 | 0.88 | 0.68% / 0.11% | 0.28% / 0.14% |
| buf 1,000 | 0.30 | 0.79 | 0.62 | 0.88 | 0.61 / 0.10 | 0.41 / 0.13 |
| buf 4,000 | 0.38 | 0.81 | **0.51** | 0.87 | 0.50 / 0.10 | **0.61** / 0.12 |
| high-error | 0.34 | 0.82 | 0.45 | 0.88 | 0.55 / 0.09 | 0.94 / 0.11 |
| ours + EWC | 0.58 | 0.72 | 0.79 | 0.90 | 0.31 / 0.16 | 0.20 / 0.14 |
| SFT (no replay) | – | – | – | – | 1.02 / 0.11 | 0.39 / 0.10 |
| **SEL (last experience only)** | – | – | – | – | **0.39** / 1.08 | **0.22** / 0.38 |
| window (last 3) | 0.42 | 0.64 | 0.73 | 0.89 | 0.33 / 0.22 | 0.25 / 0.12 |
| JEL | 0.50 | 0.82 | 0.85 | 0.97 | 0.31 / 0.10 | 0.24 / 0.09 |

**Local anomalies need history, and the 2,000 reservoir already supplies most of it.**
- SEL ranks local anomalies 10× worse than JEL (1.08% vs 0.10%).
- Ours (0.11%) is close to JEL on Philadelphia. The window (0.22%) is worse than ours despite training on 16–27k records.
- The remaining local AP gap is 0.06 for Philadelphia and 0.09 for Chicago.

**Global anomalies do not need history.**
- SEL, trained on one experience, ranks them as well as JEL (0.39% / 0.22%).
- Continual fine-tuning ranks them worse: SFT 1.02% on Philadelphia.
- EWC restores them to JEL level (0.31% / 0.20%).

This points at the **warm-started / long fine-tuning path**, not at memory coverage. Ash & Adams (2020) report that warm-started networks generalise worse than freshly initialised ones at equal training loss. That is a published result for supervised learning; here it is only an analogy and a hypothesis.

**The city-dependent buffer effect lives almost entirely in global-anomaly AP.**
- Philadelphia global AP rises with M: 0.30 → 0.27 → 0.38 for M = 1k → 2k → 4k.
- Chicago global AP falls with M: 0.62 → 0.68 → 0.51.
- Local AP is flat in both cities.

Candidate mechanisms for global anomalies, all testable:
- **(i) Contamination.** A larger reservoir keeps more injected global anomalies (each with an extreme amount), teaching the numerical head that extreme amounts are normal. This predicts the same sign in both cities unless the gate excluded different numbers. Exclusions vary from 0 to 809 per run, so log them.
- **(ii) Rollback / canary interplay** (H-B above).
- **(iii) Seed noise** (Finding A).

**False-alarm composition** among the top-1% false alarms, out of about 54 per experience for Philadelphia and 47 for Chicago:
- **Ours** flags normals whose vendor appeared in the **immediately previous** experience: 33 / 55 on Philadelphia, 41 / 47 on Chicago. Only about 21 per experience come from rare (≤ 2 in history) dept×vendor pairs.
- **JEL**'s false alarms are dominated by **genuinely novel vendors** (20 of 51, irreducible for any model of history) and rare pairs (36).
- The memory-attributable category is "vendor seen in older history but not in the last experience". It is 16 vs 9 for JEL on Philadelphia and 5 vs 7 on Chicago.

**So a perfect memory could remove at most about 7 of ~55 top-1% false alarms on Philadelphia and about 0 on Chicago.** Ours over-alerts on familiar records, which suggests miscalibration from the fine-tuning path rather than missing history.

## 4. Literature (all citations checked; published results only, not this project's)

| Work | Selection idea | Relevance here |
|---|---|---|
| Vitter (1985), "Random Sampling with a Reservoir", ACM TOMS 11(1):37–57, doi:10.1145/3147.3165 | Uniform sample of a stream of unknown length in one pass, O(M) memory (Algorithm R/Z) | Our `random` rule. Unbiased for the history distribution, but under-represents the tail. |
| Chaudhry et al. (2019), "On Tiny Episodic Memories in Continual Learning", arXiv:1902.10486 | Plain experience replay; repeated training on tiny memories improves rather than hurts generalisation | Supports keeping a small buffer. Their setting is supervised class/task-incremental. |
| Aljundi, Lin, Goujaud, Bengio (2019), "Gradient based sample selection for online continual learning" (GSS), NeurIPS 32, arXiv:1903.08671 | Choose samples to maximise gradient diversity (constraint-reduction view); cheap greedy variant | Our `diversity` rule is a latent-space proxy. True GSS needs per-sample gradients (≈ 2.6×10⁵ params, feasible on CPU for 2k–7k candidates only). |
| Aljundi, Caccia, Belilovsky, Caccia, Charlin, Tuytelaars (2019), "Online Continual Learning with Maximal(ly) Interfered Retrieval" (MIR), NeurIPS 32, arXiv:1908.04742 | Retrieve, *at training time*, the memory samples whose loss would rise most under the virtual update | A retrieval rule, not a storage rule. Pairs naturally with a large store (Candidate 1). |
| Rebuffi, Kolesnikov, Sperl, Lampert (2017), "iCaRL", CVPR, pp. 2001–2010, arXiv:1611.07725 | Herding: greedily pick exemplars whose running mean best matches the class feature mean | Mean matching keeps the centre of the data, which is the opposite of what an anomaly detector's tail needs. |
| Borsos, Mutný, Krause (2020), "Coresets via Bilevel Optimization for Continual Learning and Streaming", NeurIPS 33, arXiv:2006.03875 | Weighted coreset via bilevel optimisation and a kernel proxy | Principled, but the bilevel solve is heavy for 6 days on CPU. Future work. |
| Bang, Kim, Yoo, Ha, Choi (2021), "Rainbow Memory", CVPR, pp. 8218–8227, arXiv:2103.17230 | Diversity by per-sample uncertainty (under augmentation) for blurry-boundary streams | Blurry boundaries match our stream (shared departments, shrinking target dept). Uncertainty becomes "surprisal stratum" in Candidate 2. |
| Chrysakis & Moens (2020), "Online Continual Learning from Imbalanced Data" (CBRS), ICML, PMLR 119:1952–1961 | Class-balancing reservoir sampling for imbalanced, temporally correlated streams | Template for stratified reservoir (Candidate 2), with strata = departments / rarity bins instead of classes. |
| Hayes, Kafle, Shrestha, Acharya, Kanan (2020), "REMIND", ECCV, arXiv:1910.02509 | Compressed replay: store product-quantised features, not raw inputs | Not needed: raw tabular records are already ~60 B. |
| Shin, Lee, Kim, Kim (2017), "Continual Learning with Deep Generative Replay", NIPS, arXiv:1705.08690 | Generator produces pseudo-data of the past | For categorical tables, a generator adds error for no storage gain. |
| Wiewel & Yang (2019), "Continual Learning for Anomaly Detection with Variational Autoencoder", ICASSP, pp. 3837–3841 | Generative replay for a VAE anomaly detector | They report some degradation over continued generative replay, attributed to limited VAE capacity. Evidence against generative replay here. |
| Dalle Pezze, Anello, Masiero, Susto (2022/2024), "Continual Learning Approaches for Anomaly Detection", arXiv:2212.11192 | Compressed replay (SCALE) for image anomaly detection | Image domain only; compression motive irrelevant for 60-B rows. |
| Herurkar et al. (2026), "TaskFusion: Continual Anomaly Detection for Heterogeneous Tabular Data", arXiv:2606.11844 (preprint, not peer reviewed) | Tabular dataset distillation as replay + outlier exposure | Closest tabular continual-anomaly-detection work. Abstract claims gains over fine-tuning and other CL baselines across 21 datasets. Not verified beyond the abstract. |
| Ash & Adams (2020), "On Warm-Starting Neural Network Training", NeurIPS 33, pp. 3884–3894, arXiv:1910.08475 | Warm-started models generalise worse than fresh ones; "shrink and perturb" fix | Plausible explanation for Finding D (fresh models win on global anomalies). |

Not found or not verified: no published replay-selection rule specific to **unsupervised tabular anomaly detection under drift** was confirmed, beyond TaskFusion (abstract only).

## 5. Answer: is the 2,000-record memory the fundamental limitation?

**No, for three reasons.**
1. **Storage is trivial.** All history is 4–5 MB, so "memory" in the RAM sense cannot be the limit. The real constraint is compute, and JEL buys its result with 4.6× the training time.
2. **Chicago's gap closes without more memory.** With the *same* 2,000 buffer, adding EWC reaches Chicago 0.89–0.90 vs JEL 0.94, and periodic retraining is 0.94. The Chicago gap is stability and governor dynamics.
3. **Selection has a small ceiling on Philadelphia.** The decomposition in §3D shows the gap is mainly global-anomaly ranking, which a history-free model (SEL) already gets right, so it is about the fine-tuning path, not data selection. The memory-attributable share of Philadelphia's false alarms is about 7 of 55 at the 1% budget.

**Can a better selection rule recover JEL-level detection?** On its own, probably not. Selection rules moved Philadelphia by +0.02 to +0.08 and Chicago by −0.10 to +0.0, within or near noise, while JEL is +0.17 / +0.12 above the reference. A selection rule *combined with* EWC, or with a compute-matched large store, might close part of the Philadelphia local gap (local AP 0.76 → 0.82 at most). Both candidates below are hypotheses.

### Candidate 1 (primary): store everything, replay a fresh subsample every epoch (compute-matched)

Store S_{e−1} = all gated records of E_1..E_{e−1}. In epoch t of experience e, draw R_t uniformly without replacement, |R_t| = m. Per-epoch loss:

L_t(θ) = 1/(n_e + w·m) · [ Σ_{x∈E_e} ℓ(x;θ) + w · Σ_{x∈R_t} ℓ(x;θ) ]

Two variants:
- **C1a (coverage only):** m = 2,000, w = 1. Identical compute to today. Over 30 epochs it touches |S|·(1 − (1 − m/|S|)^30) ≈ 55% of a 74.6k history, about 41k distinct records, vs 2,000 now.
- **C1b (JEL-matched weighting):** w = |S_{e−1}|/m, so E[L_t] equals the JEL objective (1/N)·Σ_all ℓ. Equivalently, keep w = 1 and set m ≈ n_e·|S|/n_e, but that costs JEL compute. Use the weight with gradient clipping, or a capped w ≤ 5 as a middle point.

Cost and effort:
- **Memory:** Philadelphia 4.75 MB (1.4 MB with int16 codes); Chicago 3.9 MB (1.2 MB); vs 0.1 MB now.
- **Compute:** C1a equals today (~16 min/run). C1b also equals today (only the weight changes).
- **Code:** about 20 lines, a new `rule="store_all"` returning a new random subsample per call to `replay_indices()`. It is called once per epoch, so this works without touching the loop.
- **Gate:** keep a fixed 2,000 random reference so the gate is not confounded.

What it isolates: C1a tests **coverage** (more distinct history at equal compute); C1b tests **weighting**.

Falsification, on fresh seeds 5–9, both cities, rollback **off**, EWC both off and on, so the governor does not confound:
- If C1a − reservoir-2000 (paired) is < +0.03 AUPRC on Philadelphia with a 95% CI including 0, and Philadelphia local AP does not rise above 0.78, coverage is **not** the limit.
- If C1b does not reach ≥ 0.74 on Philadelphia (within 0.04 of JEL 0.78), weighting is not the limit either. The gap is then attributed to the fine-tuning path (Finding D).
- If C1 lowers Chicago global AP (more stored anomalies replayed), contamination (H-C / mechanism i) is supported.

Feasibility: 2 variants × 2 cities × 5 seeds × ~16 min ≈ 5.3 h CPU, about 1.5 h with 4 parallel runs. Fits the window.

### Candidate 2 (bounded memory): tail-stratified reservoir with an anomaly guard

Keep M = 2,000. Compute a model-free rarity score r(x) = Σ_f −log p̂_f(x_f), plus optionally a dept×field pair term, from running count tables. Count memory: Σ cardinalities ≈ 5.6k (Philadelphia) / 4.3k (Chicago) int64 counters ≈ 45 KB; with pairwise dept×(vendor, contract) about 10 × (3,598 + 1,939) ≈ 55k counters ≈ 0.45 MB, or a sparse dict.

Algorithm:
1. Partition r into B = 5 quantile strata over records seen so far.
2. Allocate quotas q_b ∝ π_b^α, where π_b is the stratum share. α = 1 is the current reservoir, α = 0 is uniform; use α = 0.5.
3. Run a separate reservoir per stratum (CBRS-style, Chrysakis & Moens 2020).
4. **Guard:** never admit records above the 99th percentile of r or of model surprisal (the `filtered` idea at 1%), to limit injected-anomaly intake.
5. Optional unbiasedness: importance weight w_b = π_b·M/q_b in the loss.

Memory: 2,000 × 60 B = 0.12 MB + ≤ 0.45 MB counts ≈ **≤ 0.6 MB**. Compute: one counting pass per experience, under 1 s.

Falsification, on fresh seeds 5–9, rollback off:
1. **Mechanism check.** Among top-1% false alarms, the "rare-pair" and "older-history vendor" categories must fall vs reservoir-2000 by ≥ 20%. If they do not, the tail was not the problem.
2. **Contamination check.** Measured injected-anomaly fraction in the buffer must be ≤ the reservoir's. If it is higher, the guard failed; expect the high-error failure on Chicago.
3. **Outcome.** Paired AUPRC Δ ≥ +0.03 on Philadelphia with Chicago Δ ≥ −0.02. A Chicago loss like high-error's (−0.10) rejects the rule.

## 6. Cheap diagnostics before any new run (no training; can reuse saved scores or one logging pass)

1. **Log buffer composition** per experience: injected-anomaly count, department mix, rarity strata. Needs a one-line logging hook, so **future runs**.
2. **Report the 5-seed reference** for any buffer comparison. The 3-seed reference is biased (Chicago 0.824 vs 5-seed 0.789; Philadelphia 0.605 vs 0.617).
3. **Report global vs local AP separately** (§3D). This is the clearest statement of *where* the gap to JEL lives, it is free, and it is suitable for the report.

## Files
- Deliverable: `<scratchpad>\research\08_replay.md`
- Scripts: `<scratchpad>\research\a08\an.py`, `...\a08\b.py`, `...\a08\c.py`, `...\a08\d.py`
