# Shared brief for all research agents (Phase 1–2: investigation only)

Repository root: `d:\SCHOOL\Carleton university\Machine Learning - COMP5116F\Project Control tower`
(Windows; use the Read/Grep/Glob tools; Python is `py -3.12`; 12 logical CPU cores, **no GPU**).

## HARD RULES
- **Read-only.** Do NOT modify, create or delete any file inside the repository. Do not run git commands that
  change state. Do not start training runs or long computations (a short read-only script of <2 min is OK if needed,
  e.g. to inspect data shapes; write scripts only into the scratchpad research folder).
- Write your full deliverable to `<scratchpad>\research\<NN>_<topic>.md`.
- **Never invent papers, authors, years, DOIs, or reported numbers.** Every citation must be verified via web search /
  fetch of the actual paper page (arXiv, DOI, ACM/IEEE/Springer, proceedings). If you cannot verify, say "unverified"
  and do not list it as evidence. Distinguish *published results* from *this project's results*.
- Never claim an improvement for this project that has not been measured. Proposals are hypotheses.
- Your final message (returned to the director) must be a SHORT summary (≤ 350 words): top 3 findings, top 2
  recommendations with a one-line justification each, and the path of your deliverable file.

## The project (course project, COMP5116, Carleton University)
"Control Tower": continual anomaly detection for financial/audit transaction streams. Inspired by Hemati et al. 2022
("Continual learning for anomaly detection in continuous auditing", reproduced in Week 1; `research paper.pdf`).
Original proposal: `Control tower project.pdf`. Course report instructions: `COMP5116-ProjectReportInstruction.pdf`.
Report: `report/main.tex` (compiled PDF `report/main.pdf`, 16 pages; limit 12–14).

### Data and stream (predict-then-learn, 10 experiences E1..E10)
- **Philadelphia** and **Chicago** city payments (`data/raw/*.csv`, processed `data/processed/*_seed0.npz`). Tabular,
  mostly categorical fields (vendor, department, account, amount bins...). No real fraud labels: anomalies are
  **injected** (global = random unseen value combinations, local = rare combinations; see `src/controltower/data/payments.py`,
  `configs/scenarios/linear_spread.yaml`). Main scenario "linear_spread": 20 injected anomalies in each of E5..E10
  (10 global + 10 local), ~9,000 records per experience on Philadelphia; chance AUPRC ≈ 0.003.
- **Elliptic** Bitcoin (`data/elliptic/`): 203,769 txs, 49 time steps, 165 features (93 local + 72 aggregated),
  labels 4,545 illicit / 42,019 licit / rest unknown; **edge list exists** (`elliptic_txs_edgelist.csv`) but is unused.
  5 time steps per experience; standardised with E1 stats, clipped ±10. Dark-market shutdown at step 43 (E9).
  Chance AUPRC ≈ 0.128 on labelled rows.
- Seeds 0–4 = main comparison, 0–2 = ablations. A seed changes the injected-anomaly draws, canary set and model init;
  the underlying city records are the same for all seeds. **Seeds 0–4 are contaminated by repeated inspection.**

### System (code in `src/controltower/`, runner `scripts/run_pipeline.py`, configs `configs/*.yaml`)
- M1 model `models/masked.py`: per-field embeddings (16), MLP 256-128, latent 32, masked-feature prediction
  (mask ratio 0.3). Score = **field surprisal** (sum of per-field −log p of the true value) — `scoring.py`. Also
  recon error, latent kNN, IsolationForest, fused (mean percentile rank).
- M2 continual training `training/loop.py`, `training/strategies.py`: fine-tune each experience 30 epochs + replay memory
  2,000 records (random/diversity/high-error/filtered rules); optional EWC (λ=1e4).
- M3 drift gate `drift.py`: MMD permutation test on latent codes + ADWIN on surprisal; breadth (share above 99th pct)
  decides regime change vs anomaly; excludes high-surprisal records from training. Design note `docs/design/drift_gate.md`.
- M4 analyst feedback `feedback.py`: top 1% alerts labelled by a simulated analyst (uses ground truth); confirmed normals
  are replayed and used to re-rank: s' = s·(1 − γ·1[dist to nearest confirmed normal ≤ ε]), γ = 0.5.
- M5 canary `governance.py`: frozen known-good (500) / known-bad (≤100; 80 on cities) set; calibrated threshold;
  rollback if canary recall drops > δ = 0.05.
- Baselines `stream_baselines.py`: periodic retraining (fresh model on all data after E1, E4, E7, E10), sliding window
  (last 3), SEL, JEL (all data, every experience), Isolation Forest, XGBoost with one-experience-delayed labels.

### Final results (5 seeds; `results/tables/*.md`, raw per-run CSVs `results/final/*.csv`, numbers `results/tables/numbers.json`)
AUPRC / AV@80% (share of records alerted to reach 80% recall, lower better):
| Method | Phil AUPRC | Phil AV | Chic AUPRC | Chic AV | Ell AUPRC |
|---|---|---|---|---|---|
| Ours (gate+feedback+canary, no EWC) | 0.62 | 1.1% | 0.79 | 0.9% | 0.08 |
| Ours + EWC (post hoc) | 0.72 | 0.6% | 0.89 | 0.3% | 0.08 |
| FT + replay (v1) | 0.56 | 1.4% | 0.74 | 0.9% | 0.08 |
| EWC + replay | 0.68 | 0.6% | 0.90 | 0.3% | 0.08 |
| Periodic retraining | 0.76 | 0.4% | 0.94 | 0.3% | 0.08 |
| JEL | 0.78 | 0.4% | 0.94 | 0.3% | 0.08 |
| Isolation Forest | 0.21 | 17.6% | 0.20 | 19.6% | 0.07 |
| XGBoost (delayed labels) | 0.58 | 24.6% | 0.67 | 19.1% | 0.80 |
Ablations (seeds 0–2, no EWC, ref = ours 0.61/0.82): no rollback Chicago 0.71; no gate 0.61/0.79; no feedback
0.59/0.87; mask 0.5 → 0.71/0.82; buffer 4000 → 0.68/0.75; diversity → 0.67/0.80. Scoring ablation (pre-feedback):
field surprisal 0.60/0.94, recon 0.38/0.62, latent kNN 0.07/0.07, IF 0.24/0.18, fused 0.46/0.51.
Rollbacks per run (of 9): 4.2 / 3.4 (0.6 / 0.0 with EWC). Training min: ours 16/13, +EWC 23/19, periodic 30/24, JEL 73/59.
Known problems: hypothesis (fewer alerts at 80% recall than scheduled retraining) not supported; modules add little on
top of EWC+replay; feedback hurts Chicago; Elliptic unsupervised below chance; synthetic anomalies; 3-seed ablations.

### Useful docs
`docs/plan_changelog.md` (#1–#60, every decision), `docs/audit/audit-4-dec4.md`, `docs/design/week4_runs.md`,
`docs/literature/novelty_check.md`, `results/logs/pipeline_runs.md`.

### Constraints for any proposal
CPU only, 12 cores; one full 5-seed × 3-dataset pass of a neural method ≈ 1.5–2 h wall clock with 4 parallel runs;
the whole Week 4 grid was ~27 h. Calendar: about 6 days remain (Week 5 Dec 7–11 includes report finalisation).
Proposals must be feasible in that window or explicitly marked "future work".
