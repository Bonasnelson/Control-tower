# Approach draft (Week 3): review package

Prepared by the master for the partner's review. **Partner review: PENDING** until the user confirms it happened.

## Compile status
- Compiles with tectonic 0.17.0 (`tectonic -X compile report/main.tex`). No errors, no undefined references or
  citations, and both figures render without overlaps. The whole report is 10 pages so far.
- The Approach runs from the bottom of page 2 to the middle of page 6, about 3.6 pages against a 3.5-page target.
- One layout warning remains, outside the Approach: an overfull box (78 pt) in `tab:baselines` (Week 1 table). It is
  left for the Week 4 table script, which regenerates the tables.

## What changed (`report/main.tex` §3, `report/figures/`, `report/references.bib`)
1. Hypothesis paragraph (the `\todo` is removed): fewer alerts at equal recall than scheduled retraining, auditable
   and reversible updates, and the 20% target stated as set before any result.
2. Overview paragraph and **Figure 2** (`figures/pipeline.tex`): one predict-then-learn experience through M1–M5.
3. **Figure 1** (architecture): a dashed box shows where z is used (gate, feedback re-rank, diversity memory). The
   bottom row was moved down: it overlapped the top row, which only showed once the figure was compiled. The figure
   order is now 1 = architecture, 2 = pipeline.
4. New subsection **3.2 Learning process**. **Eqs. 1–5 are the learning process**: (1) masked reconstruction loss,
   (2) EWC, (3) training set G_e ∪ M_{e-1} ∪ N_e, (4) gated set G_e, (5) canary accept/rollback rule.
5. Scoring moved into its own subsection 3.3 (Eqs. 6–7), so Eqs. 1–5 stay together.
6. M2: the `filtered` rule (missing before, changelog #32), memory size formula 2,000·(8F + 4K) bytes, and one
   sentence saying the VAE replay was not built (#36).
7. New M3 (Eqs. 10–12: MMD, ADWIN cut, decision), M4 (Eq. 13: re-rank) and M5 (Eq. 14: canary recall and calibrated
   threshold; E-23 audit-log fields).
8. Bibliography: `gretton2012kernel` (MMD two-sample test). 20 entries, all cited. 14 numbered equations in total.
9. No dataset description was added. The per-dataset MB values belong in Experiments §4.1 (Week 4).

## Equations against the code (checked by the code agent)
| Eq. | Text | Code | Match |
|---|---|---|---|
| 1 `eq:mfr` | Masked fields' error summed over the batch, divided by the mask count | `models/masked.py:83-87` (`loss`) | yes |
| 2 `eq:ewc` | λ/2 Σ Ω(θ−θ*)², Fishers summed, 2,048 records of G_{e'}, batches of 64 | `training/strategies.py:54-89` (`EWC`) | yes. The Fisher uses the gated indices, because `after_experience` receives `keep` |
| 3 `eq:replay` | D_e = G_e ∪ M_{e-1} ∪ N_e, each ≤ 2,000 | `training/loop.py:88`, `strategies.combine_hooks`, `feedback.py:74` | **fixed in the text**: the code concatenates, so duplicates are seen twice; the text now says so |
| 4 `eq:gated` | G_e = E_e, or the records with s_surp ≤ τ_e | `drift.py:234-249`; `scripts/run_pipeline.py` passes `keep` to `train_experience` | yes |
| 5 `eq:canary` | Accept if R_c ≥ R_c(θ_acc) − δ, else restore θ_acc; e = 1 accepted | `governance.py:105-121` (`commit`) | yes. Only the weights are restored (stated in the text) |
| 6–7 scorers | s_rec, s_surp, s_lat, s_IF | `scoring.py:60-118`, `masked.py:91-104` | unchanged since audit 3 |
| 8–9 memory | k-center, high-error (filtered: text only, no equation) | `strategies.py:191-216` | yes |
| 10 `eq:mmd` | Unbiased MMD², RBF, median bandwidth η, 200 permutations | `drift.py:87` (`mmd_permutation_test`; the p-value adds 1 to the count and to the denominator) | yes |
| 11 `eq:adwin` | Variance-based cut, chunks of 250 of s_surp, R_e then E_e | `drift.py:136-147`, `adwin_cut` | yes |
| 12 `eq:gate` | first / stable / regime / anomaly, α = 0.01, β = 0.05 | `drift.py:183` (`decide`), `assess` | yes. Analyst confirmation: share of known fraud above τ < 0.5 (`drift.py:246`) |
| 13 `eq:rerank` | s(1 − γ·1[min dist ≤ ε]), γ = 0.5, ε = 1st percentile of random-pair distances in E_e | `feedback.py:85-93` | yes |
| 14 `eq:canary-recall` | t = Q_0.99 of s_surp on C⁻, recall above t; fixed t in the uncalibrated variant | `governance.py:95-103` | yes |

All parameter values in the text match `configs/pipeline.yaml` and `configs/train.yaml`.

## Open questions for the review
1. **Length.** About 3.6 pages. If Experiments needs room, the Scoring subsection (the four scorers, which only matter
   for ablation 2) could shrink to a short paragraph.
2. **Is "Learning process" (Eqs. 1–5) the right reading of the schedule's "equations 1 to 5"?** The gate's own
   statistics follow later (Eqs. 10–12).
3. **Should the analyst confirmation rule (< 50% known fraud above τ) stay in the Approach** or move to Experiments
   setup? It is a simulation choice, not part of the method.
4. **First full-run results (seeds 0–2).** Is the gate's behaviour on Elliptic (`anomaly` in every experience during
   the smoke run) something the Approach should anticipate? The text currently describes only the mechanism, which
   is correct either way.
