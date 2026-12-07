# 15 — Independent scientific review (Research Agent 15)

Role: a skeptical outside examiner (course grader or workshop reviewer). Read-only. I read the brief, all 13 specialist
deliverables (02–14), `report/main.tex` §1, §3 and §4 (the parts on claims, the hypothesis, M4, the data and the
deviations), the proposal (`Control tower project.pdf`) and the grading instructions
(`COMP5116-ProjectReportInstruction.pdf`). I re-checked the five most important claims against the code and data myself.
My own scripts are in `...\scratchpad\research\r15\` (`cap_check.py`) plus inline one-off checks. Each ran in under
2 minutes. No repository file was changed.

Labels: **[verified]** = I re-ran or re-read it myself. **[agent N]** = taken from a deliverable without re-checking.
**[new]** = a measurement made for this review. Every number is from this project's seeds 0–4, which were already
inspected during development, so all of them are exploratory.

---

## 0. Verdict in one paragraph

The project is an honest, well-instrumented negative result, and that is worth more than the team may think. As
submitted, though, it has **one validity defect that can change a headline number** (the Chicago vocabulary rule uses
the labels), **several reporting statements that are false or one-sided** (cost, "near-duplicates", independence of
the seeds, the canary), and **no second-order classical baseline**. A grader can fairly ask for that baseline, because
the anomaly generator rewards exactly that family of detectors. A full redesign in 6 CPU-days is not defensible. A small
set of corrections is mandatory. At most **one** targeted, pre-registered experiment fits the time, run on fresh
injection seeds. The one I would back is a single-variable fix to the continual update rule (§5.3). It is
diagnosis-driven, keeps the system the course asks you to present, and gives a clean, falsifiable claim whichever way
it comes out.

---

## 1. Verification of the five most consequential claims

### (a) The Chicago vocabulary cap keeps anomaly values by using labels — **CONFIRMED, and the effect is larger than any agent measured**
- Code, `src/controltower/data/payments.py::encode` l.168–173 **[verified]**: when a field has more than `max_vocab`
  values, the top 1,999 are kept and then
  `keep |= set(col[df["group_key"].isin([GLOBAL_ANOMALY, LOCAL_ANOMALY])])`. `configs/chicago.yaml` sets
  `max_vocab: 2000`. Philadelphia has `null`, so only Chicago is affected. The rule fires on both `vendor_name` and
  `contract_number`.
- The report (main.tex l.576–577) says only "we cap them at 2,000 values and merge the rarer ones into a single 'other'
  value". The label-dependent exception is **not disclosed**.
- **[new]** `r15/cap_check.py` finds the codes kept *only* because of this rule (vendor 101: 100 anomaly rows and 5
  normal rows; contract 97: 97 anomaly rows and 169 normal rows). It maps them back to `__OTHER__` and re-runs Agent 5's
  count scorer unchanged (same stream, seeds 0–4, E5–E10):

  | Count detector, Chicago | as shipped: all / global / local | cap without the anomaly exception: all / global / local |
  |---|---|---|
  | pair_cond_mean | 0.954 / 0.959 / 0.908 | **0.502 / 0.289 / 0.631** |
  | Chow–Liu | 0.633 / 0.479 / 0.560 | 0.240 / 0.034 / 0.401 |
  | AVF (marginals) | 0.499 / 0.932 / 0.031 | 0.043 / 0.080 / 0.003 |

  For count models the "≈ JEL on Chicago" result is **mostly produced by this rule**. Without it, a global anomaly's
  fake vendor becomes `__OTHER__`, which is a common value. Rare normal contract values that a local anomaly happened to
  copy also lose their own code. The neural model was not re-run, so its sensitivity is **unmeasured**. It consumes the
  same codes, and Agents 6 and 9 show that global anomalies are ranked mainly through the unseen-vendor term. So the
  Chicago neural AUPRC (0.79–0.94) should be presumed inflated to an unknown degree.
- Nuance: mapping to `__OTHER__` is not the only label-free choice. A causal UNK code (Agent 10, P1) would keep "new
  vendor" detectable, but then the fake vendor competes with legitimately new vendors, as it already does on
  Philadelphia. Either label-free choice is valid. The shipped one is not.

### (b) Every seed uses the same pool of injected anomalies — **CONFIRMED**
- `scripts/run_pipeline.py::load_dataset` l.74: `load_or_prepare(name, root, seed=0)` **[verified]**. Only
  `chicago_seed0.npz` and `philadelphia_seed0.npz` exist in `data/processed/`. The run seed enters only
  `build_experiences(..., default_rng(seed))`, the canary draw and model initialisation.
- `governance.py::build_canary` l.66–69 **[verified]** takes the known-bad canary set from `unused_bad`, the pool records
  that the stream does not use. Within a run the canary and the test anomalies are disjoint. They are still the same
  generator, the same 200-record pool, and across seeds the same records. Agent 12 estimates about 60% overlap of test
  anomalies between any two seeds.
- Consequence: the seed standard deviations leave out injection variance, and the "5 seeds" are not 5 independent anomaly
  samples. The rollback module is validated on a held-out sample of the test generator.

### (c) Periodic retraining's training time is inflated by its retrain after E10 — **CONFIRMED (both accountings must be shown)**
- **[verified]** from `results/final/*_s[0-4].csv`, `train_seconds`:

  | minutes per run, mean of 5 seeds | all updates | excluding the update after E10 |
  |---|---|---|
  | Phil periodic / ours / ours+EWC | 29.6 / 16.3 / 23.2 | **17.1** / 15.4 / **21.4** |
  | Chic periodic / ours / ours+EWC | 23.7 / 13.1 / 18.8 | **13.8** / 12.3 / **17.5** |

  Periodic seed 0 on Philadelphia retrains on 9,000 / 37,120 / 62,829 / 79,098 records (E1/E4/E7/E10), taking
  111 / 350 / 579 / 709 s. The E10 retrain never scores an evaluated experience. Excluding it, periodic is **cheaper**
  than ours+EWC and about as expensive as ours.
- Main.tex l.130 ("although it trains about twice as long") and l.750–751 ("about half … about three quarters") are true
  only under the all-updates accounting, and only with CPU contention from 4 parallel runs (Agent 14: about 1.6×
  slowdown). Counting E10 is defensible as amortised deployment cost, but it has to be stated, and the other accounting
  has to be shown next to it. The report's efficiency argument for "ours" does not survive the second accounting.

### (d) Chicago AUPRC is about 0.888 before the re-rank and 0.789 after — **CONFIRMED**
- **[verified]** `chicago_full` mean over seeds 0–4 of the per-run means over E5–E10: `raw_auprc` **0.888**
  (0.940/0.915/0.953/0.841/0.790) and `auprc` **0.789** (0.833/0.857/0.781/0.726/0.748). `chicago_full_ewc`:
  0.933 → 0.892. Philadelphia `full`: 0.602 → 0.617; `full_ewc`: 0.715 → 0.720.
- So all of "feedback hurts Chicago" is the **latent ε-ball re-rank**. The confirmed-normal replay is not the cause.
  Main.tex l.461–463 ("so that only near-duplicates of a dismissed alert are affected") is contradicted by Agent 9's
  measurement that 15–46% of Chicago records are discounted. I did not re-run that count, but the size of the AUPRC loss
  is consistent with it.
- Side check on Agent 9's mechanism **[new]**: in `chicago_full_s0`, the median embedding norm of the global-anomaly
  vendor rows is 1.60 in v1 (other vendors 2.26) and **0.0000 in v6** (other vendors 0.51). The collapse under coupled
  L2 in Adam is real. Agent 9's "0.000 in *every* saved model" is slightly overstated, since v1 is not collapsed yet.
  **PARTLY** on that detail, **CONFIRMED** on the mechanism.

### (e) The count-model pilots (Agents 3 and 5) — **PARTLY CONFIRMED: the ordering is fair, the comparisons are not**
I read both scripts (`r05/count_baselines.py`, `scripts03/ad_pilot03.py`).
- **Predict-then-learn ordering is correct** in both. Agent 5 scores `exps[e]` with counts from `exps[:e]`. Agent 3
  scores experience e and only then adds its counts. Neither uses labels to train. Anomalies already in earlier
  experiences enter the counts, as they do for the neural model. Amount bins come from training data only (Agent 5 has
  an overflow bin; Agent 3 uses E1 edges). Both use the same `build_experiences` stream and the same AUPRC function.
  The two independent scripts agree on the pairwise-conditional score (0.53/0.95 and 0.54/0.945), which is a mild
  replication.
- **What is not fair:**
  1. **They inherit the label-dependent Chicago vocabulary**, see (a). Removing it takes pair_cond_mean from 0.954 to
     0.502. The Chicago "count ≈ JEL" claim is not valid evidence.
  2. **Choosing the variant after seeing results.** Agent 5 tried 4 variants and reports the best per city (Chow–Liu on
     Philadelphia, pairwise mean on Chicago). Agent 3 tried 3. All of this was on seeds that had already been inspected.
  3. **Wrong comparator.** The pilots are "JEL-like" (all history, no forgetting, no gate, no re-rank), but they are set
     against "Ours" *after* the harmful re-rank. The fair comparators are JEL/periodic, or `raw_auprc`. Against JEL
     (0.78 Philadelphia), every count variant is lower. Chow–Liu 0.72 is the closest, and it was selected after the
     fact.
  4. Minor: the 500 canary normals are not removed from E1. The vocabulary size `V` comes from the full table, so the
     pilots are as transductive as the neural model. AV@80 uses an unstable argsort, which matters for count scores
     because they have many ties.
- Defensible reading: **on Philadelphia, where nothing leaks, a second-order count model reaches 0.53–0.72 AUPRC in
  seconds. That is the level of the continual neural system, below JEL/periodic.** That is enough to make a count
  baseline mandatory. It is not enough to claim that "counts beat the network".

---

## 2. Contradictions between agents, adjudicated

| # | Contradiction | Evidence on each side | Adjudication |
|---|---|---|---|
| C1 | **Agent 2: forgetting of long-tail values / memory coverage** vs **Agent 8: "not a memory problem, the fine-tuning path"** | A2: at E5 (same data, about the same compute, no anomaly trained yet) SFT trails JEL by 0.13–0.15 on Philadelphia. 9.5–16% of E10 normals carry a value absent from the previous experience. A8: the gap sits mostly in *global*-anomaly AP. SEL (one experience, fresh model) ranks globals as well as JEL. Changing the buffer size moves AUPRC within seed noise. Only about 7 of 55 top-1% false alarms are "memory-attributable". Ours over-alerts on vendors seen in the immediately previous experience. | **Agent 8 is right that storage or coverage is not the binding limit.** A8's buffer analysis (3-seed reference bias, non-monotone in M) beats A2's use of the buffer-4000 ablation as support. A2 itself flagged the Chicago contradiction. **Agent 2's optimizer mechanism is the bridge, and it is better supported than A2 knew.** A fresh coupled-L2 Adam with 30 epochs drives the embedding rows of absent values toward zero. This was measured on real checkpoints by A6 and A9 and spot-checked by me (§1d). Stale and unseen values then become indistinguishable, which is a *fine-tuning-path* artefact that *looks like* tail forgetting. JEL avoids it because every value gets data gradients. EWC partly blocks it by anchoring parameters. A8's finding that false alarms involve recent vendors is not explained by this, so the causal claim is **unresolved**. A single-variable run settles it: SFT/ours with AdamW (or weight decay 0 on embeddings) and a persistent optimizer, everything else fixed. If the E5 gap roughly halves, the mechanism is confirmed. If not, it is refuted. |
| C2 | Agent 3 (pairwise counts: Philadelphia 0.54, Chicago 0.945) vs Agent 5 (Chow–Liu: Philadelphia 0.72, Chicago 0.63) | Different estimators, both chosen from several variants | Not a real contradiction. Both are second-order count models, and which one is "best" flips by city, which is a sign of selection noise. The Chicago numbers do not hold up without the vocabulary leak (§1a). Pre-declare **one** estimator before any fresh run. |
| C3 | Agent 6 (amount likelihood: +0.06 to +0.09 AUPRC, zero training) vs Agent 5 / Agent 11 (amount is the generator's 2–5× q99.9 signature) | A6 itself states that it exploits the injection recipe and leaves the method ranking unchanged | **Do not pursue it as an improvement.** Report the *defect* only: the amount contributes < 0.1 nats, so the score ignores amount. Any gain from fixing it is a gain against the generator. |
| C4 | Agent 9 novelty guard (Chicago 0.789 → 0.905) vs injection validity | All global anomalies carry a never-seen value, so the guard is nearly an oracle for this injector (A9 says so) | The guard's *principle* is defensible (an analyst cannot have vouched for a value they never saw), but its measured gain is generator-inflated. P1 (reason-code match) is less tied to the injector, but it gains only +0.007 over raw. The honest minimal statement is "the re-rank harms; raw is 0.888". |
| C5 | Agent 7 (continual ⊕ periodic hybrid = best AUPRC, 0.804/0.954) vs Agents 2/13 (the only honest selling point of CL here is compute) | The hybrid costs the sum of both trainings | Both statements hold. They answer different questions. The hybrid does not support the efficiency hypothesis and is a "two models beat one" result. A reviewer would call it unsurprising. Discussion only. |
| C6 | Brief: "a seed changes the injected-anomaly draws" vs Agents 5, 12 and the director's correction | Code (§1b) | The correction is right. The report's own wording (l.638, "random draws of the stream, the canary set and the model") is accurate, but it must also say outright that the anomaly pool is fixed. |
| C7 | Agent 2 treats EWC as "protecting knowledge" vs Agents 2, 10 and 12 suggesting EWC "freezes" | λ sweep non-monotone; total loss barely falls under EWC; rollbacks drop to about 0 | Unresolved. A "train on E1 and freeze" baseline (zero extra training: score E2–E10 with JEL v1 or periodic v1, already saved) would settle it. If a frozen E1 model is close to ours+EWC, the CL story is "stability wins because drift is weak". This is cheap and worth doing. |
| C8 | Agent 4 (the gate is null for structural reasons) vs report contribution 2 ("a drift gate that separates new normals from anomalies") | τ is calibrated in-sample (breadth 8–11% under no shift). Regime change is confirmed every time, so exclusion is almost never used. Point anomalies are unique and scored before they are learned. | Agent 4 is right. The contribution bullet overclaims. Rephrase it as "a drift monitor that detects the department contraction. Its exclusion path is inactive in this benchmark." |

---

## 3. Challenges (as a reviewer would raise them)

### 3.1 The original hypothesis
- "≥ 20% fewer alerts at equal recall than scheduled retraining" was stated *before* results, which is good, and it is
  clearly **refuted** (ours 1.1%/0.9% vs periodic 0.4%/0.3%; 5/5 seeds on both cities, Agent 12). The report says so.
  Keep it that way.
- The post-hoc `full_ewc` reaches "matches on Chicago". That rests on a Chicago AV@80 metric at its floor (≈ 0.27%;
  40–47% of cells at the floor, Agent 12 A9). On AUPRC, ours+EWC is **below** periodic in 5/5 Chicago seeds (−0.053).
  "Matches periodic on Chicago" must become "is at the metric's floor together with periodic; AUPRC is lower in 5/5
  seeds".
- The literature that Agent 13 verified (GDumb, budgeted CL, Wild-Time, Ash & Adams, joint training as the standard
  upper bound) means the negative result was *predictable*. The report should say so instead of presenting it as a
  surprise. That framing turns it into a positive point for a grader.

### 3.2 Novelty
- Masked-feature modelling for tabular AD exists (NPT-AD, MCM). Pseudo-likelihood scoring is Besag 1975. Pairwise
  categorical anomaly scores go back to Das & Schneider 2007. Replay, EWC, ADWIN/MMD, canary and rollback are all
  standard. The report's own claim ("our contribution is their combination … and its evaluation with operational
  measures", l.242–243) is the right, modest one. The Approach section must not describe M1 as novel. MCM and NPT-AD
  must be cited (Agent 13).
- The one genuinely new and interesting finding is a *diagnostic* one, not a method: the coupled-weight-decay /
  fresh-Adam collapse of embedding rows in continual fine-tuning of a categorical density model, and how it interacts
  with the score and the latent re-rank. It is untested as a cause of the gap (C1), but it is the best candidate for a
  "what we learned" contribution.

### 3.3 Baseline quality
- **A second-order count baseline is missing**, and that is a fair reviewer demand. The generator creates locals by
  breaking field co-occurrence and globals from unseen values. A detector built on pairwise co-occurrence is the obvious
  competitor. With the vocabulary leak removed, the pilot puts it near the continual system on Philadelphia and well
  below it on Chicago, but this has to be measured properly.
- **The Isolation Forest is a straw man for categorical data.** It uses marginal-frequency features, which cannot see
  local anomalies at all (AP ≈ 0.01, Agent 11). Report it as "a marginal-frequency detector", or replace it with
  AVF + a pairwise model. Do not use it to argue that "classical methods are weak".
- **The XGBoost AV@80 (24.6% / 19.1%) is an artefact.** E5 has no labels, so all scores are tied, and the tie-break puts
  the appended anomalies last (Agent 12 A7). Alphabetically contiguous anomaly codes also help XGBoost (A6). It uses
  100% of delayed labels. It is a label-rich reference, not a competitor.
- **Missing cheap baselines that already exist in saved artefacts:** a frozen E1 model (C7) and "retrain every k" for any
  k, derived from JEL checkpoints (Agent 14 §3.1). Both cost scoring only.

### 3.4 Validity of the synthetic injection
1. **One fixed pool of 200 anomalies** across seeds (§1b). Variance is underestimated, and the seeds are not independent
   anomaly samples.
2. **The canary comes from the same generator** (§1b). Rollback is model selection on a held-out sample of the test
   distribution, which a real auditor would not have. "Canary rollback is the most useful module" is therefore an upper
   bound for fraud of the same type.
3. **Locals are maximally corrupted.** Every non-department field is swapped independently, k = 5–6. Agent 5's stress
   test shows detectability collapsing toward k = 1 (Chow–Liu Philadelphia 0.42 → 0.12). The realistic single-field
   miscoding case was never run on the neural model. The benchmark measures the *easiest* dependency anomaly.
4. **Globals are trivially marked**: two never-seen tokens plus an amount of 2–5× q99.9. Min-max scaling on the full
   table, including these amounts, compresses normal amounts toward 0 (Agents 6, 10, 11).
5. **Transductive vocabulary** (all future and anomaly values have rows from E1) and the **label-dependent Chicago keep
   rule** (§1a).
6. **The city "drift" is synthetic.** Department slices are shuffled and there is no temporal order. The only real
   shift is a department contraction at E7–E8 caused by departments running out of records (Agent 4). No claim about
   "real-world drift" can rest on the cities.
7. **Elliptic:** every unsupervised method is below chance, and seeds vary only the model initialisation (A11).
   Elliptic can only carry a negative "limits" result.

### 3.5 Significance
- With n = 5, an exact non-parametric test cannot reach two-sided p < 0.05 (minimum 0.0625). The 3-seed ablations cannot
  reach p < 0.25 (Agent 12). Seeds 0–4 were inspected repeatedly, and `full_ewc` was chosen on seeds 0–2.
- What is robust: ours < periodic (5/5 seeds, both cities, bootstrap CIs exclude 0). What is not established: "the
  modules add on top of EWC+replay" (Philadelphia +0.04 in 4/5 seeds; Chicago −0.01), every ablation ranking, the
  mask-ratio effect (non-monotone, inside rollback variance, Agent 6), and the city dependence of the buffer effect
  (Agent 8 Finding A).
- The report must not use "significant", and should show per-seed paired differences (dot plot or k/5) instead of
  p-values.

### 3.6 Justification of each module

| Module | Evidence it earns its place | Reviewer verdict |
|---|---|---|
| M1 masked model + field surprisal | Surprisal ≫ recon / kNN / IF / fused in the scoring ablation. Mechanistically sound (pseudo-likelihood, Agent 5). | **Justified as the scorer.** Whether it beats pairwise counts is unknown until §3.3 is run. Reason codes are a real operational plus. |
| M2 replay (2k reservoir) | FT+replay ≈ SFT. Buffer variants are within noise. | **Weakly justified.** Storage is not the constraint (whole history is 4–5 MB). Say so. |
| M2 EWC | Largest single gain (+0.11 / +0.13 over SFT). Removes nearly all rollbacks. | **Justified empirically**, but it may act as "freezing" (C7). Keep the post-hoc label. |
| M3 drift gate | Null ablation. Structurally inactive (Agent 4). | **Not justified as an anomaly/normal separator.** Keep it as a monitor that detects the E7–E8 contraction, or present it as a failed component. |
| M4 feedback re-rank | Costs Chicago −0.10 in every configuration. The "near-duplicates" statement is false. | **Harmful as designed.** It must be reported as the cause of the Chicago drop. Do not ship it in the demo dashboard. |
| M4 confirmed-normal replay | Neutral or slightly positive (raw ≥ no_feedback) | Fine. It uses about 1% labels, so the label budget must appear next to the unsupervised baselines. |
| M5 canary rollback | Chicago no-rollback 0.71 vs 0.82 (3 seeds). It is also a "boiling frog" (accepts slow drift, Agent 8). | **Useful, but an upper bound**: the canary comes from the test generator (§1b). It also partly *compensates* for the optimizer kick of the fresh Adam (Agent 10). |

---

## 4. Judgement of the candidate directions

Scales: defensibility, test-set-tuning risk, and feasibility in about 6 CPU-days (H = high, M = medium, L = low).

| Candidate | Scientific defensibility | Risk of test-set tuning | Feasibility (6 days, CPU) | Comment |
|---|---|---|---|---|
| **Count / Chow–Liu model** as a *baseline* | **H** (missing obvious baseline, classical literature) | **M–H**: 4+ variants have been seen on all seeds. Pre-declare one (I would pick pairwise-conditional mean, the only one two agents replicated, or Chow–Liu for being a normalised likelihood) and run on fresh injection seeds | **H** (seconds per run, about 2 h of coding) | Mandatory as a baseline. **Not defensible as a replacement method**: the Chicago advantage is the vocabulary leak (§1a) and Philadelphia is below JEL. Must be run on the leak-free encoding. |
| Warm-start cumulative update (shrink & perturb, k ≪ 30 epochs on all history) | **M–H** (Ash & Adams; optimises the right objective) | **M** (λ, σ and k are new knobs; pre-fix them) | **M** (about half a day of code + 1.5–2 h per 5-seed 2-city pass) | Gives up the memory-bounded premise: it is "cheap JEL". The legitimate claim is compute: "JEL-level AUPRC at ≤ periodic cost". It is likely to work, and therefore not very informative about CL. Second choice. |
| Full-history replay at equal compute (store everything, resample 2k per epoch) | **H** (directly tests coverage vs fine-tuning path, C1) | **L–M** (rule fixed a priori; weight w is the only knob) | **H** (about 20 lines; same compute as today) | A good *diagnostic*. A null result is informative (it confirms Agent 8). Pairs well with the update-rule fix as a 2×2, but that doubles the runs. |
| Reason-code feedback (P1) | **M** (principled: a dismissal vouches only for the values that triggered it) | **M–H** (designed after seeing the failure on these seeds; gain over raw only +0.007/+0.02) | **H** | Not worth a run slot. Switching the re-rank off (γ = 0) or describing P1 as future work is enough. The *finding* (the re-rank harms, and why) is the contribution. |
| Snapshot ensemble (K = 3 accepted versions) | **M** (Huang et al.; zero training) | **M** (about 7 combiners tried; K chosen after the fact) | **H** (minutes) | Small, consistent (+0.01) and uninteresting. Fine as one ablation row, labelled exploratory. Does not address the research question. |
| Continual ⊕ periodic hybrid | **L–M** (two models beat one is expected) | **M** | **H** (scores exist) | Costs the sum of both. Contradicts the efficiency framing. Discussion paragraph at most. |
| Drift-triggered retraining (MMD trigger vs schedule) | **M** (directly on the hypothesis's comparator; ROSFD precedent) | **M** (trigger threshold; the city "drift" is a construction artefact) | **H** if simulated from saved JEL checkpoints (scoring only, Agent 14) | Cheap and on-topic, but the only drift is the department contraction, so the result says more about the benchmark than about drift-aware AD. Second-tier. Needs a random-trigger control. |
| Leak-free re-encoding (causal vocabulary + UNK, no label-keep rule, E1-fitted amount scaling) | **H**: a validity fix, not an improvement | **L** (no knob is tuned for performance, if specified a priori) | **M**: about 3 h of code. Every reported number then needs re-running. A minimal set (ours+EWC, periodic, EWC+replay, count baseline; 2 cities; 6–8 fresh injection seeds) ≈ 10–14 h of machine time | **The Chicago keep rule must at minimum be disclosed.** A re-run is the only way to know whether the Chicago ranking survives. If any experiment slot is used, the encoding fix should be built into it rather than run separately. |

---

## 5. Independent recommendation

### 5.1 Mandatory corrections, regardless of any redesign (report text, no runs needed)
1. **Disclose the Chicago label-dependent vocabulary rule** (`encode` l.172) and its measured effect on count detectors
   (§1a: 0.95 → 0.50). State that the neural model's sensitivity is unmeasured and that Chicago absolute numbers are
   likely inflated. Fix the sentence at main.tex l.576–577.
2. **State that one pool of 200 injected anomalies is shared by all seeds**, and that the canary known-bad set comes from
   the same pool and generator. Qualify "canary rollback is the most useful module" as an upper bound for fraud of the
   same type.
3. **Report the training cost under both accountings** (with and without the update after E10) and mention CPU
   contention. Remove or qualify "twice as long" (l.130) and "half / three quarters" (l.750–751).
4. **Attribute the Chicago feedback loss to the re-rank**: give raw vs final (0.888 → 0.789; with EWC 0.933 → 0.892),
   correct "only near-duplicates … are affected" (l.461–463), and state the label budget (about 1% oracle verdicts,
   perfect analyst).
5. **Replace "matches periodic on Chicago"** with the AV-floor caveat and the 5/5-seeds-lower AUPRC (Intro l.135–136,
   Results).
6. **Rephrase contribution 2 (gate)** as a monitor whose exclusion path is inactive here, with the in-sample-τ
   explanation.
7. **Qualify the baselines**: IF = marginal-frequency detector (blind to locals by construction). XGBoost = label-rich
   reference, with the E5 tie artefact (report AV with E5 excluded or "n/a") and contiguous anomaly codes.
8. **Threats to validity**: synthetic department-mix drift (no temporal order), maximally corrupted locals (k = 5–6),
   transductive vocabulary and min-max scaling over data including the anomalies, amount effectively ignored by the
   score, Elliptic seeds vary only initialisation, all statistics exploratory (n = 5 cannot reach p < 0.05 exactly).
   No "significant".
9. **Position the novelty correctly**: cite MCM / NPT-AD (masked tabular AD), AVF / Das & Schneider (categorical
   pairwise), GDumb / budgeted CL / Ash & Adams (retraining ≥ CL is expected).
10. Add the **global/local AP split** (zero compute, Agents 8 and 11). It is the clearest description of where the gap
    lives.

These ten points fit in roughly one page of edits, and the report is already over length (16 pages against a limit of
12–14). Make room by cutting text, not tables.

### 5.2 Is a redesign defensible in the time available?
**No, a redesign is not defensible. One targeted experiment is.** Reasons:
(i) The course grades the *approach you designed* and its honest evaluation. Swapping in a count model or an ensemble
three days before the deadline would replace the Approach section with an untested method. (ii) Every candidate was
motivated by the same inspected seeds, so anything new can only be confirmatory on **fresh injection seeds**, which
requires the small `--data-seed` change (Agent 12, V2). (iii) A 6-day window holds about one confirmatory batch of
10–14 h plus report work (Agent 14). (iv) The mandatory corrections already change several headline sentences, and they
come first.

### 5.3 The one direction I would back: a single-variable fix to the continual update rule
**Intervention (pre-registered, nothing else changes):** in `training/loop.py`, replace `Adam(weight_decay=1e-5)`
re-created every experience by **AdamW with no decay on embedding and head-bias parameters, keeping the optimizer state
across experiences**. Apply it to `full_ewc` (the current best system) and to `ft_replay` (to test the mechanism without
EWC masking it). Run it **on the leak-free encoding** (correction 1 built in), with **fresh injection seeds**
(n = 6–8), against periodic, EWC+replay, the pre-declared count baseline and the frozen-E1 model. Cost: about 2 h of code
and tests, then about 10–14 h of machine time (one night plus a day).

**Why this one:** it follows from the strongest mechanistic evidence in the investigation (embedding-row collapse
measured on real checkpoints by Agents 6 and 9 and by me; it explains part of the global-anomaly gap and the
re-rank's collateral damage). It is one change, with no new hyper-parameters, so test-set tuning risk is minimal. It
keeps the system the report describes. Both outcomes can be reported. It also answers the open contradiction C1.

**Claims it could legitimately support** (on this synthetic injection design, two cities, n = 6–8 fresh injection
seeds, with pre-registered margins):
- *Mechanism*: "Coupled weight decay with a re-initialised Adam collapses the representation of absent categorical values
  during continual fine-tuning. Removing it changes the E5 gap to joint training by X," with the per-seed paired
  differences. Either a confirmation or a refutation is publishable as a course finding.
- *Comparison*: "With the corrected update, the continual system is / is not within m = 0.05 AUPRC of periodic
  retraining at ≤ its training cost under both accountings." This is a non-inferiority test (Agent 12's template),
  not "better than".
- *Baseline context*: "A pairwise count model reaches Y on the same stream." Whatever Y is, the reader learns how much
  the network adds.
- *Validity*: "Chicago results with and without the label-dependent vocabulary rule."

**Claims it cannot support:** real-fraud detection, the original "≥ 20% fewer alerts" hypothesis (refuted, and it stays
refuted), anything about Elliptic, any significance claim on seeds 0–4, generalisation to other anomaly types (the k = 1
stress test would be needed; future work).

**Fallback if there is no run slot:** submit with the ten mandatory corrections plus the zero-compute analyses
(global/local split, frozen-E1 and retrain-every-k scored from saved checkpoints, raw-vs-reranked AUPRC). That is a
complete, defensible negative-result report.

---

## Files
- This review: `<scratchpad>\research\15_review.md`
- Vocabulary-leak check: `<scratchpad>\research\r15\cap_check.py`
  (reuses `r05\count_baselines.py`; output reproduced in §1a)
