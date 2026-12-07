# Approach vs code check (W5-3), 2026-12-07

Every equation and rule of `report/main.tex` §3 (Approach) was read against the code that produced the results. "Match" means the code computes what the text states, with the same constants. Line numbers refer to the working tree at the time of the check.

## Equations

| Report | What it states | Code | Result |
|---|---|---|---|
| Eq. (1) `eq:mfr` | Masked-field loss: mean error over the masked fields of the batch, CE for categorical, squared error for numerical; each field masked with prob. ρ, at least one per record | `models/masked.py:107` (`random_mask`), `:115` (`loss`: `(err * mask).sum() / mask.sum()`), `:99` (`_field_errors`) | Match |
| Rare-value prior (text) | Extra `[UNK]` row per categorical field; inputs replaced with prob. p_u in training; values seen < k_u times so far enter as `[UNK]`; counts restored on rollback | `models/masked.py:64` (`observe`), `:71` (`_unk_inputs`); counts are registered buffers, so they are part of `state_dict` and restored by `governance.py:114` | Match. Text said "every input token"; the code replaces categorical inputs only. **Text fixed** ("every categorical input") |
| Eq. (2) `eq:ewc` | Penalty λ/2 Σ Ω (θ − θ*)²; Ω = mean over mini-batches of squared gradients, summed over experiences; θ* = latest snapshot; 2,048 records, batches of 64, λ = 10⁴ | `training/strategies.py:54` (`fisher_diag`), `:73` (sum and anchor), `:88` (`0.5 * lambda * penalty`); `configs/train.yaml` `ewc_lambda` | Match |
| Learning process (text) | New Adam optimiser per experience | `training/loop.py:94` | Match (O1 = persistent AdamW exists behind a flag, used only in the clean test) |
| Eq. (3) `eq:replay` | D_e = G_e ∪ M_{e−1} ∪ N_e, concatenated (duplicates seen twice), reshuffled per epoch; memory refreshed from G_e after training | `training/loop.py:103` (concatenation per epoch), `strategies.py:223` (`combine_hooks`), `:191` (`after_experience` gets the gated indices) | Match |
| Eq. (4) `eq:gated` | G_e = E_e if first/stable/confirmed regime, else records with s_surp ≤ τ_e | `drift.py:234` (τ), `:246` (confirmation: fraud share above τ < 0.5), `:249` (`keep = new_idx[~above]`) | Match |
| Eq. (5) `eq:canary` | Keep the update if R_c(new) ≥ R_c(accepted) − δ, else roll back; δ = 0.05 | `governance.py:112` (`degraded = recall < prev − delta`), `:114` (`load_state_dict`) | Match |
| Eq. (6) `eq:score-model` | s_rec: errors with nothing masked; s_surp: sum over j of the error of field j with field j alone masked | `scoring.py:56` (`_masked_recon_fields`), `models/masked.py:123` (`field_scores`) | Match |
| Reference scores (text) | Latent k-NN (k = 10); Isolation Forest, 200 trees, value frequencies + numerical fields, at most 50,000 fitting records | `scoring.py:81`, `:104`; `stream_baselines.py:31` (`MAX_FIT`), `:65` (`iforest_scores`, used in tests 2–3) | Match |
| M2 rules (text) | Reservoir; k-center and high-error on buffer ∪ ≤ 5,000 candidates; filtered drops the top 5 % of buffer ∪ G_e then reservoir; 2,000 × (8F + 4K) bytes | `strategies.py:179`, `:196`, `:213`, `:216`; `scripts/run_pipeline.py` (`buffer_mb`) | Match |
| Eq. (7) `eq:mmd` | Unbiased MMD² with RBF kernel, bandwidth = median pooled squared distance, ≤ 1,000 codes per side, p from 200 permutations | `drift.py:87` (`mmd_permutation_test`, diagonal dropped, +1 correction), `GateConfig` (`n_mmd`, `n_perm`) | Match |
| ADWIN (text) | δ_A = 0.002 on means of chunks of 250 records of s_surp, R_e then E_e | `drift.py:169` (`adwin_cut`), `GateConfig` | Match |
| Eq. (8) `eq:gate` | first / stable / regime / anomaly with α = 0.01, β = 0.05, τ = 99th percentile on R_e = M_{e−1} | `drift.py:183` (`decide`), `:226` (first), `GateConfig` | Match. The gate reads the raw score, before the feedback re-rank (`scripts/run_pipeline.py:185`) |
| Eq. (9) `eq:rerank` | s' = s (1 − γ 1[nearest confirmed normal ≤ ε_e]); γ = 0.5; ε_e = 1st percentile of 2,000 random-pair latent distances in E_e | `feedback.py:99` (ε), `:103` (`rerank`, `eps_ball` mode), `FeedbackConfig` | Match. N_{e−1} is capped at the last 2,000 confirmed normals (`feedback.py:88`), as in Eq. (3) |
| M4 alerts (text) | Top ⌈1 % ⌉ of the re-ranked score; top-3 reason codes; verdicts after scoring | `feedback.py:57`, `:132`; order in `scripts/run_pipeline.py:169–183` (score → re-rank → review → gate → train → canary) | Match |
| Eq. (10) `eq:canary-recall` | t = 99th percentile of canary-good scores under each version; R_c = share of canary-bad above t; 500 good from E_1, ≤ 100 unused known-bad | `governance.py:97` (`evaluate`), `:56` (`build_canary`), `CanaryConfig` | Match |
| Eq. (11) `eq:fisher` | p_k = #{s' ≥ s}/(n + 1) within the experience; T = −2 Σ log p_k | `fusion.py:34` (`rankdata(-s, "max") / (n + 1)`), `:39` | Match |
| Peaks over threshold (text) | GPD on exceedances over the 95th percentile; threshold with exceedance rate q | `fusion.py:108` (`spot_threshold`) | Match |
| Learned weights (Results) | Logistic regression on −log p from the verdicts on past top-1 % alerts; weights ≥ 0 | `fusion.py:82` (`LearnedWeights`) | Match |

## Text corrected in this check
1. Learning process: "our default system uses replay without EWC" was out of date; it now says the Week 4 system used replay without EWC and the system with EWC is arm F of the tests.
2. Combining detectors: the text said T "replaces s_surp for the alerts". In the experiments T is computed from the saved scores and each continual model's gate, feedback and canary use its own score. The text now says so.
3. Rare-value prior: "every input token" became "every categorical input".
4. Figure 2 caption: one sentence on how the final detector uses the loop (one loop per continual model, combined with periodic retraining and Isolation Forest by Eq. (11)).

## Figures
- Figure 1 (`figures/architecture.tex`) matches `MaskedFeatureModel` (unchanged since audit 3).
- Figure 2 (`figures/pipeline.tex`) matches the order in `scripts/run_pipeline.py:160–210`.

No code was changed by this check.
