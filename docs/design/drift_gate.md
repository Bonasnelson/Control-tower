# Drift gate (M3): design note

Owner: master (approved with the code agent on 2026-12-03). Code: `src/controltower/drift.py`.
Tests: `tests/test_drift.py`. Plan reference: Week 3 plan §3. Changelog #41.

## What it does
The stream is predict-then-learn. Before the model trains on a new experience E_e, the gate asks two questions:
1. **Did the data shift?**
2. **Is the shift broad?** A broad shift is a regime change that the model should learn, after an analyst confirms
   it. A narrow shift is a few anomalous records that the model must not learn.

The gate does not change any score. It decides which records of E_e the model trains on, and so which records can
enter the replay buffer.

## Inputs
| Input | Meaning |
|---|---|
| `model` | The current model, trained through E_{e-1}. The masked model needs `latent()` and `field_scores()` |
| `ref_idx` | The reference set R: the replay buffer, or at most 2,000 records of E_{e-1} when no buffer exists |
| `new_idx` | The records of E_e |
| `new_scores` (optional) | The field surprisal s_surp of `new_idx`, computed by the pipeline for prediction and reused here |
| `labels` (optional, evaluation only) | 1 known fraud, 0 normal, -1 unknown. Used only by the simulated analyst who confirms a regime change |

## Statistics
1. **Latent MMD.** The latent codes z of R and E_e are subsampled to at most n = 1,000 each. The statistic is the
   unbiased MMD² with an RBF kernel. Its bandwidth is the median pairwise distance of the pooled sample. The p-value
   comes from a permutation test with 200 permutations on the precomputed kernel matrix.
2. **ADWIN** (Bifet & Gavaldà, 2007). Our own implementation (no `river` dependency) uses the variance-based cut
   ε_cut = sqrt(2/m · σ²_W · ln(2/δ')) + 2/(3m) · ln(2/δ'), with δ' = δ/|W|, m the harmonic mean of the two
   sub-window sizes, and δ = 0.002. Its input stream is the means of chunks of 250 records of s_surp: first the
   chunks of R, then those of E_e (in a fixed random order). `adwin_cut` is true if a cut is found while chunks of
   E_e are being added.
3. **Breadth.** τ_e is the 99th percentile of s_surp on R. The breadth b_e is the share of E_e records with
   s_surp > τ_e. A stable stream gives about 0.01.

## Decision (α = 0.01, β = 0.05)
| Condition | Decision | Training set D_e |
|---|---|---|
| e = 1 (no reference) | `first` | all of E_e |
| p ≥ α and no ADWIN cut | `stable` | all of E_e |
| (p < α or ADWIN cut) and b_e ≥ β | `regime_change`, sent to the analyst | confirmed: all of E_e; not confirmed: E_e \ {s_surp > τ_e} |
| (p < α or ADWIN cut) and b_e < β | `anomaly` (narrow) | E_e \ {s_surp > τ_e} |

The simulated analyst confirms a regime change when known fraud makes up less than 50% of the records above τ_e.
Known fraud means injected anomalies, or illicit transactions in Elliptic. Excluded records are still scored and
alerted. They are only kept out of training and out of the buffer.

**Correction to plan §3 (master).** The plan also sent "no shift but records above τ" to `anomaly`. τ is a
percentile, so about 1% of every experience lies above it, and `stable` would never happen. The corrected rule is:
no shift means `stable`, and the model trains on everything.

## Outputs
`GateReport` (one per experience): `experience, decision, confirmed, mmd2, p_value, adwin_cut, breadth, tau,
n_new, n_excluded, n_excluded_injected, seconds`. `n_excluded_injected` uses evaluation labels and is reported
only, never used for a decision. `DriftGate.reports` collects them; the pipeline writes them to CSV and JSON.

## Connections
- **Training loop.** New optional hook `TrainHooks.before_experience(model, e, idx) -> idx`, called by
  `run_regime("finetune")` before `train_experience`. Without it, the behaviour is unchanged. The returned indices
  go to `train_experience` and then to `after_experience`, so the replay buffer never sees excluded records.
- **Scoring.** The gate uses `training.loop.score_records` (field surprisal) and `training.strategies.embed`
  (latent codes), the same functions as the scorers and the diversity buffer.
- **Replay.** `DriftGate(reference=buffer.replay_indices)` uses the buffer as R. Without a buffer, the gate keeps
  a sample of the previous experience.

## Tests
- MMD: p > α for two samples of one distribution, and p < α after a mean shift.
- ADWIN: a cut after a mean shift, and no cut on a stationary stream.
- Decision table: all four rows, using stubbed statistics.
- `stable` excludes nothing.
- Excluded records never reach the replay buffer.
- Same seed, same reports.
- The pipeline without a gate is unchanged (the existing tests still pass).
