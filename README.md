# Control Tower (DriftLedger)

A drift-aware, explainable continual-learning system for anomaly detection in payment audits
(COMP 5116 Machine Learning, Carleton University, Fall 2026, Bonaventure and Chang Lee). The report is
`report/main.tex`; the proposal is `Control tower project.pdf`.

The system scores each new period of records before it learns from it. It has five modules:

- **M1**: a masked-feature detector whose per-field errors give the score and the reason codes;
- **M2**: a replay memory;
- **M3**: a drift gate;
- **M4**: analyst feedback;
- **M5**: canary governance, with rollback and an audit log.

The final detector combines, with Fisher's rule on rank p-values, four detectors:

- our continual system with EWC (F);
- the same system with a rare-value `[UNK]` prior (U);
- periodic retraining (P);
- an Isolation Forest (IF).

Every claim in the report rests on one of three pre-registered tests run on fresh seeds.

## 1. Setup

```bash
git clone <repo> && cd <repo>
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
python -m pip install -r requirements-lock.txt   # exact versions of the report's runs (or requirements.txt: minimums)
python -m pip install -e .
python -m pytest -q                 # about 1 minute on a CPU; no data download needed
```

- `pytest` runs 152 tests. The 6 dashboard API tests are skipped until `app/requirements.txt` is installed; with it,
  158 tests run.
- `requirements-lock.txt` pins the versions every run used: Python 3.12, PyTorch 2.6 (CPU), NumPy 1.26, pandas 2.2,
  scikit-learn 1.4, SciPy 1.13, XGBoost 3.4.
- With newer libraries everything runs and the tests pass, but the Isolation Forest input of the fused detectors can
  change in the third decimal on Chicago. In the fresh-clone check with scikit-learn 1.9 and pandas 3.1, test 3's
  Chicago H9 difference moved from +0.001 to −0.001; the conclusions stayed the same.
- On Windows with several Pythons installed, use `py -3.12` instead of `python`.
- All runs use the CPU only.

## 2. Data

| Dataset | Source | Rows used |
|---|---|---|
| Philadelphia City Payments FY2017 | OpenDataPhilly (Carto table `city_payments_fy2017`) | 238,894 raw; 180,684 in the top-10 departments |
| Chicago Payments | data.cityofchicago.org `s4vu-giwb` (rows with a department) | 192,175 raw; 134,563 in the top-10 departments |
| Elliptic Bitcoin | Kaggle `ellipticco/elliptic-data-set`, same files on the PyTorch Geometric mirror | 203,769 transactions, 49 time steps |

```bash
python scripts/download_data.py              # Philadelphia + Chicago -> data/raw/
python scripts/download_data.py --elliptic   # Elliptic -> data/elliptic/
python scripts/prepare_data.py               # encode the cities, print the 10-experience streams
```

`data/` is not in git.

**Data snapshots.** The runs used the files downloaded on 22 November 2026:

| File | Rows | SHA-256 |
|---|---|---|
| `philadelphia_city_payments_fy2017.csv` | 238,894 | `88b1ae64719a0fafa4f9bf3eed241503078031f185c447b079f04c9d01ea1946` |
| `chicago_payments.csv` | 192,175 | `bad0cefc7e9dfcf5c406eb2e58b083d200ff2eba2d8e314b6c62f4fabe090edc` |

The Philadelphia file is fixed, and a new download gives the same file. **The Chicago portal keeps growing:** on
7 December 2026 it returned 194,048 rows. A new download therefore gives a different Chicago stream, and
`scripts/test*_stats.py` stop with an assertion, because the rebuilt stream no longer matches the stored runs. To
reproduce the Chicago numbers, use the 22 November snapshot (ask the authors) and check its hash with
`sha256sum data/raw/chicago_payments.csv`.

All city anomalies are **synthetic**: global and local anomalies are injected as in Hemati et al. (2022). On Elliptic
the illicit labels are real. See "Deviations from the paper" below before comparing numbers with the paper.

## 3. Running the modules

One call of `scripts/run_pipeline.py` runs one dataset and one or more seeds through all five modules. Per experience it:

1. scores the new records before learning from them (M1);
2. turns the top 1% into alerts with reason codes and simulated analyst verdicts, and re-ranks later scores (M4);
3. runs the drift gate (M3);
4. fine-tunes with replay (M1, M2), optionally with EWC;
5. runs the canary accept / rollback step (M5).

```bash
python scripts/run_pipeline.py --dataset chicago --quick                 # 2-epoch smoke run (about 1 min)
python scripts/run_pipeline.py --dataset philadelphia --seeds 0 1 2      # full system (30 epochs, ~15 min per seed)
python scripts/run_pipeline.py --dataset chicago --set strategy.ewc=true --name full_ewc   # + EWC (arm F)
python scripts/run_pipeline.py --dataset chicago --set strategy.ewc=true \
       --set train.unk_p=0.05 --set train.unk_k=5 --name full_ewc_unk    # + [UNK] prior (arm U)
```

| To change | Option |
|---|---|
| One module off | `--variant no_gate`, `no_feedback`, `no_rollback` or `fixed_threshold` (M5 threshold not recalibrated) |
| All modules off (model v1) | `--variant off` |
| Retraining regime instead of continual training | `--regime quarterly` (periodic), `window`, `sel` or `jel` |
| Other detectors | `--regime iforest` or `--regime xgboost` (delayed labels) |
| Replay rule (M2) | `--set strategy.replay_rule=diversity` (also `high_error`, `filtered`) |
| Test-data protocol | `--set data.seed_injection=true --set data.label_free_cap=true` (fresh anomalies per seed, label-free Chicago vocabulary cap) |
| Name of the outputs | `--name <name>` |

All settings are in `configs/pipeline.yaml` (gate, feedback, canary, variants) and `configs/train.yaml` (model and
training).

Outputs, one set per run:

- `results/pipeline/<dataset>_<name>_s<seed>.csv`: one row per experience, with AUPRC, Recall@1%, alert volume at
  80% recall, gate decision, canary recall and rollback;
- `..._audit.json`: gate reports, analyst reviews with reason codes, and canary decisions along the E-23 lifecycle;
- `scores/<...>.npz`: per-record scores, used by the fusion.

Combining detectors (`src/controltower/fusion.py`):

- `fisher(*scores)` combines rank p-values with Fisher's rule;
- `spot_threshold(s, q)` sets a peaks-over-threshold alert threshold;
- `LearnedWeights` learns detector weights from the analyst's verdicts.

## 4. Reproducing the experiments

Every run of the report is a job of `scripts/run_queue.py`. The queue skips jobs whose output exists, so it can be
stopped and resumed. Each start writes a code manifest (git commit and file hashes) to `results/final/`.

```bash
python scripts/run_queue.py --list                         # every job and its status
python scripts/run_queue.py --groups T3 --workers 4 --threads 3
```

| Group | What | Seeds | Output | Statistics |
|---|---|---|---|---|
| A1, A2, A3, C1 | Development runs: our system, baselines, our system + EWC | 0–4 | `results/final/` | `python scripts/make_tables.py` |
| B1–B8 | Ablations (B2 = scoring functions, no training) | 0–2 | `results/final/` | `python scripts/make_tables.py` |
| T | Clean test (pre-registered: `docs/design/clean_test_prereg.md`) | 10–17 | `results/clean_test/` | `python scripts/clean_test_stats.py` |
| TU, T2 | `[UNK]` constants (seed 0), then test 2 (`docs/design/test2_prereg.md`) | 0; 20–27 | `results/test2_tuning/`, `results/clean_test2/` | `python scripts/test2_stats.py` |
| T3 | Test 3 (`docs/design/test3_prereg.md`) | 28–35 | `results/clean_test3/` | `python scripts/test3_stats.py` |
| PU | Test-4 pilot, design data only (`docs/design/test4_pilot_prereg.md`) | 20–27 | `results/test4_pilot/` | `python scripts/test4_pilot_stats.py` |
| T4 | Test 4, cities pooled (`docs/design/test4_prereg.md`) | 36–39 | `results/clean_test4/` | `python scripts/test4_stats.py` |

Rough compute on a 12-core CPU with 4 runs in parallel:

- one test-3 run: 15–25 minutes;
- test 4: about 4 hours (40 runs, 6 workers × 2 threads); its pilot: about 1.5 hours (16 runs);
- test 3: about 4 hours (48 runs);
- test 2: about 6 hours (64 runs);
- clean test: about 11 hours (144 runs).

The per-record scores of the tests are in git, so the statistics scripts run without training:

```bash
python scripts/test3_stats.py          # -> results/clean_test3/stats.md and stats.json
python scripts/test4_stats.py          # -> results/clean_test4/stats.md and stats.json
```

## 5. Tables, report and checks

```bash
python scripts/make_tables.py          # development runs and ablations -> report/tables/*.tex, results/tables/*.md
python scripts/make_test_tables.py     # the four tests -> report/tables/tests.tex, report/tables/final_arms.tex
python scripts/check_report_numbers.py # every result number in report/main.tex against the result files
cd report && tectonic main.tex         # or compile on Overleaf with stylefile.sty and references.bib
```

No number in the tables is typed by hand. `check_report_numbers.py` recomputes the numbers of the abstract,
introduction, results, ablations and conclusion from the result files, and fails on any mismatch. It also runs as
part of `pytest`.

## 6. Expected outputs

These are the pre-registered tests. AUPRC is the mean over 8 seeds for E5–E10; p is the one-sided exact sign-flip
p-value, Holm-corrected.

| Test | Hypothesis | Philadelphia | Chicago |
|---|---|---|---|
| Clean test (10–17) | H1a/H1b optimizer fix O1 helps; H2 System v2 ≥ periodic − 0.05; H3 v2 > EWC + replay + O1 | all fail | all fail |
| Test 2 (20–27) | H4 Fisher(P, F) > P | +0.068, 8/8, supported | +0.094, 8/8, supported |
| | H5 Fisher(P, F) > F | +0.093, 8/8, supported | +0.108, 8/8, supported |
| | H6 Fisher(P, F) > Fisher(P, P′) | +0.056, 8/8, supported | +0.089, 8/8, supported |
| | H7 U > F | +0.011, 5/8, not supported | +0.051, 7/8, supported |
| Test 3 (28–35) | H8 Fisher(P, F, IF) > Fisher(P, F) | +0.050, 8/8, supported | +0.089, 8/8, supported |
| | H9 Fisher(P, F, U, IF) > Fisher(P, F, IF) | +0.035, 8/8, supported | +0.001, 6/8, not supported |

Test 4 (seeds 36–39) tests the alert volume at 80% recall (AV), with the cities pooled: the unit is a (city, seed)
pair (8 units), the statistic the geometric mean ratio. C4 = Fisher(P, P′, P_U, IF), the same combination with
retrained models in place of the continual ones.

| Hypothesis | Ratio (95% CI) | Units | p (Holm) | Result |
|---|---|---|---|---|
| H10 AV(F4) / AV(P) < 0.8 | 0.269 [0.161, 0.444] | 8/8 | 0.008 | supported |
| H11 AV(F4) / AV(C4) < 1 | 0.768 [0.660, 0.880] | 8/8 | 0.008 | supported |

Final detector F4 = Fisher(P, F, U, IF) in test 3:

| | Philadelphia | Chicago |
|---|---|---|
| AUPRC | 0.922 | 0.897 |
| AUPRC of periodic retraining | 0.752 | 0.686 |
| Alert volume to catch 80% of the injected fraud | 0.28% | 0.33% |
| Alert volume of periodic retraining | 0.48% | 1.97% |
| Training minutes per run | 65 | 51 |
| Training minutes of periodic retraining | 27 | 21 |

On Elliptic no unsupervised method ranks above chance (AUPRC 0.07–0.08, chance 0.128). XGBoost with delayed labels
reaches 0.80.

A re-run reproduces these numbers up to the non-determinism of multi-threaded CPU training. The statistics scripts
on the stored scores reproduce them exactly.

## 7. Demo dashboard

A read-only web dashboard. It shows only numbers read from `results/`.

```bash
python -m pip install -r app/requirements.txt   # fastapi + uvicorn (once)
cd app/web && npm ci && cd ../..                 # front-end packages (once)
python scripts/run_dashboard.py                  # http://127.0.0.1:5173 ; Ctrl+C stops both servers
```

| Page | What it shows |
|---|---|
| Overview | Baseline reproduction |
| Data stream | Records per department |
| Scoring | Scorer comparison |
| Strategies | Strategy and replay comparison |
| Alerts | Alerts with reason codes |
| Drift gate | Gate decisions and canary per experience |
| Elliptic | Status of the Elliptic data |

Checks:

- `python -m pytest -q tests/test_api.py`;
- in `app/web`: `npm run typecheck`, `npm run build`, and the value checks in `checks/`.

## 8. Layout

```
configs/                 training hyper-parameters (train.yaml), pipeline modules (pipeline.yaml), decay scenarios
src/controltower/
  data/payments.py       Philadelphia & Chicago: top-10 departments, anomaly injection, encoding, 10 experiences
  data/elliptic.py       Elliptic Bitcoin loader and stream
  models/masked.py       M1 masked-feature model (per-field scores, optional [UNK] prior)
  models/autoencoder.py  baseline one-hot autoencoder (Hemati et al., 2022)
  training/loop.py       training loop and regimes; hooks for EWC, replay and the gate
  training/strategies.py M1/M2 EWC and replay memory (random / diversity / high_error / filtered)
  drift.py               M3 drift gate: latent MMD test, ADWIN, breadth, gated update
  feedback.py            M4 alerts, reason codes, simulated analyst, re-rank, confirmed normals
  governance.py          M5 canary set, calibrated threshold, rollback, audit log
  fusion.py              rank p-values, Fisher's rule, learned weights, peaks-over-threshold
  stream_baselines.py    retraining regimes, Isolation Forest, XGBoost, Chow-Liu counts
  scoring.py, metrics.py scoring functions; AUPRC, recall@1%, alert volume, dFP
scripts/                 data, pipeline, run queue, statistics of the three tests, tables, number check, dashboard
results/                 run outputs (final/, clean_test*/), tables (tables/), logs (logs/)
report/                  LaTeX report, generated tables, figures, references.bib
docs/                    pre-registrations (design/), plan changelog, reviews, audits, research notes
tests/                   unit tests on synthetic data, plus the report-number check
app/                     dashboard (FastAPI + React)
```

## 9. Deviations from the paper's setup (read before comparing numbers)

1. **Encoded inputs are rebuilt.** The authors' encoded CSVs were never published. Philadelphia uses `fm, dept,
   char_, sub_obj, vendor_name, doc_ref_no_prefix, contract_number` plus `transaction_amount`, which gives a one-hot
   width of 5,825 against 5,588 in the paper.
2. **Chicago has changed.** The portal now exposes 6 columns, and the department is filled for 192k rows (the paper
   used 399,158 rows with 6 categorical and 1 numerical attribute). Contract numbers are capped at 2,000 values.
   - In the development runs (seeds 0–4) the cap kept the values of injected anomalies, which uses the labels. Their
     Chicago numbers are therefore optimistic.
   - The tests use a label-free cap.
3. **Anomalies** follow the paper's definitions, without the Faker library.
   - The paper's scenarios put 10 global and 10 local anomalies in the last experience.
   - Our pipeline uses `linear_spread`: 20 anomalies per experience in E5–E10.
   - The development runs share one anomaly pool across seeds. The tests draw a fresh pool per seed.
4. **JEL is true joint training** on the union of experiences.
5. **Loss scale.** We report mean BCE per input dimension. Our ΔFP × 10³ lands on the paper's scale: SEL +1.41
   against +1.40 to +1.45 in the paper, and JEL −1.44 against −1.36
   (`results/summary_philadelphia_baseline_ae.md`).
6. Departments with fewer than 10,000 records run out in experiences 7–10, as in the reference code.
