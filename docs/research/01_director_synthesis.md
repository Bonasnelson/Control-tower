# Director synthesis: Phase 1–2 research investigation (2026-12-05)

Agent 1 (Director) combines 14 independent agent reports (02–15 in this folder). Agents 2–15 ran as separate
subagents. Agent 1 is the main session. All work was read-only; no file in the repository changed.

## 1. Diagnosis: why the system underperforms
| # | Cause | Evidence (agent) | Status |
|---|---|---|---|
| D1 | **The feedback re-rank is the single largest loss on Chicago.** ε is a 1-pair quantile, tested against hundreds of confirmed normals, so it halves 15–46% of records | Chicago AUPRC 0.888 before the re-rank → 0.789 after; with EWC 0.933 → 0.892 (9, verified by 15) | Confirmed |
| D2 | **The sequential update loses rare and older values.** Adam is re-created every experience; its L2 weight decay shrinks unused embedding rows (anomaly vendor norm 1.60 → 0.00) | The gap to JEL already exists at E5 at equal data and compute (2); embedding norms (6, 9, 15) | Mechanism measured; causation untested (one run decides it) |
| D3 | **Amount is invisible to the score**: min–max over the whole table, including anomalies | ~0.05 nats against 11–13 for a new vendor (6); global-anomaly AP 0.27–0.44 against local 0.76–0.83 (6, 8, 11) | Confirmed; a fix partly exploits the generator |
| D4 | **The drift gate almost never acts**: τ is fitted in-sample, breadth on "stable" is 0.08–0.11, so 46/46 shifts are confirmed as "regime change" | Gate logs (4, 14) | Confirmed; the report's breadth claim is false |
| D5 | **The city streams have no temporal drift**: records are shuffled within departments, so experiences are i.i.d. apart from department mix (sudden drop at E7–E8) | Unseen-vendor rate equals a random re-split (4, 11) | Confirmed; this is why scratch retraining is hard to beat |
| D6 | **Elliptic: unsupervised detection is expected to fail** | AUROC 0.257 for an L2 outlier score; literature: Lorenz 2020, Qiao 2024 (11) | Matches the literature |

## 2. Validity problems (mandatory to disclose or fix)
| # | Problem | Verified |
|---|---|---|
| V1 | **The Chicago vocabulary cap keeps anomaly values using labels** (`payments.py:172`). Count scorer 0.954 → 0.502 without it; neural model not re-run | Yes (Director, 15) |
| V2 | All seeds share one pool of 200 injected anomalies (data always prepared with seed 0); about 60% overlap between seeds. The canary's known-bad set comes from the same pool | Yes (12, 15) |
| V3 | Vocabulary and amount scaling are built from the whole table, future records and anomalies included (transductive) | Yes (10, 3, 6) |
| V4 | Periodic retraining's E10 retrain is never used but counted: 17.1 / 13.8 min without it, against ours + EWC 21.4 / 17.5 | Yes (12, 15) |
| V5 | AV@80% on Chicago is at its floor in 40–47% of cells, so the "tie" is a floor effect | (12) |
| V6 | XGBoost's AV comes from the E5 tie artefact (all scores 0); about 9.5% / 2.9% from E6 on | (12) |
| V7 | The simulated analyst is an oracle; about 500 labels are used and not disclosed in the comparison | (9) |
| V8 | The k-swap test shows the injected locals favour the summed pseudo-likelihood (5–6 corrupted fields) | (5) |
| V9 | Power: 5 seeds can't go below p = 0.0625 (exact paired test); 3-seed ablations can't go below 0.25 | (12) |
| V10 | Code bug: the EWC anchor is set before the canary decides, so after a rollback the penalty pulls toward the rejected model | (14) |

## 3. Module verdicts
- **M3 drift gate:** inert on the cities and harmful on Elliptic. Recast it as a shift monitor and drop the contribution claim.
- **M4 feedback:** replay of confirmed normals is neutral; the ε-ball re-rank is harmful. Replace it with an exact reason-code match, or set γ = 0.
- **M5 canary:** the rollback helped Chicago (ablation 8), but its known-bad set comes from the test generator, so that benefit is an upper bound. With EWC it almost never fires.
- **Fused score:** fails for a known reason (equal-weight averaging with weak detectors, plus rank saturation). Remove it.
- **EWC:** the largest single gain, but chosen post hoc.

## 4. Contradictions adjudicated (by 15)
- **Agent 2 vs Agent 8:** the buffer size is not the limit (8). The optimizer/weight-decay effect on embeddings (2) is the measured link. One run decides it.
- **"Count models ≈ JEL on Chicago":** this comes from the leak (V1). There is no evidence yet that counting beats the neural model.
- **Gains from the amount term and the novelty guard:** mostly generator exploitation; they apply to all methods.

## 5. Candidate directions (feasibility in about 6 days, CPU)
| Candidate | Mechanism | Cost | Risk of test tuning | Verdict |
|---|---|---|---|---|
| C1 Leak-free encoding + fresh injection seeds | Removes V1–V3 | ~3 h code; requires rerunning all compared methods | None (it's a fix) | **Required for any new run** |
| C2 Fixed continual update (AdamW, no decay on embeddings, kept optimizer state) | Tests D2 directly | ~1 h code; same run cost as now | Low (pre-registered, single variable) | **Recommended (15, 2)** |
| C3 Reason-code feedback / γ = 0 | Removes D1 | ~1 h | Low | Include as a pre-declared setting |
| C4 Count / Chow–Liu baseline | Missing classical baseline | ~2 h, seconds to run | Medium (variant chosen after seeing results) → pre-declare one | Include as a baseline, not as the method |
| C5 Warm-started cumulative update (shrink-and-perturb) | Approach to JEL at lower cost | ~2 h + runs | Medium | Future work unless time remains |
| C6 Continual ⊕ periodic hybrid | Best measured ranking | 2× training | High (best of 7 rules) and contradicts the efficiency goal | Exploratory only |
| C7 Snapshot ensemble K = 3 | Small consistent gain, no training | minutes | Low | Optional re-scoring analysis |
| C8 Drift-triggered retraining | Fewer retrains | ~2 h | Medium; the cities have little drift | Future work |
| Full redesign (new architecture) | – | > 6 days with validation | – | **Rejected (15): not feasible** |

## 6. Options for the user
- **A. Correct and explain (no new training).** About 1–1.5 days.
  - Ten text corrections (15's list).
  - Re-scoring analyses from saved checkpoints: global/local split, pre- vs post-re-rank, cost with and without E10, count baseline on leak-free encoding.
  - Claims: an explained negative result.
- **B. A + one pre-registered experiment.** About 2–3 h of code + 10–14 h of machine time, ≈ 2 days in total including the write-up.
  - C1 + C2 + C3 on fresh seeds 10–17 with fresh injections.
  - Compared against periodic, EWC + replay, a pre-declared count baseline and a frozen-E1 model.
  - Claims: a mechanism claim and non-inferiority vs periodic (margin fixed in advance), or a clean refutation.
- **C. Full redesign.** Not feasible by Dec 11 (rejected by 15).
