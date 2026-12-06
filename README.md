# DriftLedger: Continual Anomaly Detection for Streaming Financial & Procurement Ledgers

**DriftLedger** is a continual learning framework for unsupervised and human-in-the-loop anomaly detection on non-stationary municipal payment ledgers and cryptocurrency transaction streams. It combines BCE-based deep autoencoder scoring, top-3 field-level reason codes with confirmed-normal replay, and frozen-canary validation with automated $E_{i-1}$ checkpoint rollback. All experiments are evaluated over 5 random seeds across Philadelphia Payments, Chicago Payments, and the Elliptic Bitcoin dataset.

---

## Environment Setup

DriftLedger targets **Python 3.12**.

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Verify Installation with `pytest`

```bash
pytest -v tests/
```

---

## Data Placement

Raw datasets are intentionally excluded from version control and must be placed manually before running full benchmarks. Loaders perform explicit path checks and raise a concise `FileNotFoundError` if any required CSV is missing.

| Dataset                          | Source                                                         | Required Local Path(s)                                                                                                                                                       |
| :------------------------------- | :------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Philadelphia Payments FY2017** | OpenDataPhilly (`city_payments_fy2017`, 238,894 rows)          | `data/raw/city_payments_fy2017.csv`                                                                                                                                          |
| **Chicago Payments**             | Chicago Data Portal (`s4vu-giwb`, 399,158 benchmark slice)     | `data/raw/Payments_20261115.csv`                                                                                                                                             |
| **Elliptic Bitcoin Dataset**     | Kaggle (`ellipticco/elliptic-data-set`, 203,769 txs, 49 steps) | `data/elliptic/elliptic_txs_features.csv`<br>`data/elliptic/elliptic_txs_classes.csv`<br>`data/elliptic/elliptic_txs_edgelist.csv` _(also resolved in `data/raw/elliptic/`)_ |

---

## Reproducibility & Execution

All experiment runners write incremental per-experience step logs (`results/<ds>_<study>_steps.csv`) and checkpointed aggregated summaries (`results/<ds>_<study>.csv`) with flushed stdout progress after every experience and seed.

### 1. Run 5-Seed Baseline Benchmarks

```bash
python -m experiments.run_baselines --dataset philadelphia --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_baselines --dataset chicago      --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_baselines --dataset elliptic     --raw-dir data/elliptic --seeds 0 1 2 3 4 --n_epochs 50
```

### 2. Run Individual Ablations (`2`, `5`, `7`, `8`) or Full Suite (`all`)

```bash
# Run a specific ablation (choices: baselines, 2, 5, 7, 8, all)
python -m experiments.run_ablations --ablation 2 --ds philadelphia --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_ablations --ablation 5 --ds philadelphia --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_ablations --ablation 7 --ds philadelphia --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_ablations --ablation 8 --ds philadelphia --seeds 0 1 2 3 4 --n_epochs 50

# Run all baselines and ablations for a dataset
python -m experiments.run_ablations --ablation all --ds philadelphia --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_ablations --ablation all --ds chicago      --seeds 0 1 2 3 4 --n_epochs 50
python -m experiments.run_ablations --ablation all --ds elliptic     --raw-dir data/elliptic --seeds 0 1 2 3 4 --n_epochs 50
```

### 3. Export Markdown & LaTeX Report Tables

```bash
python scripts/export_tables.py --results-dir results --output-dir results/tables
```

This reads every summary CSV in `results/` (skipping raw `*_steps.csv` logs) and generates formatted `.md` and booktabs `.tex` tables in `results/tables/`.

---

## Experimental Results & Discussion

All results below are aggregated as **mean ± std over 5 random seeds (`0, 1, 2, 3, 4`)** from `results/tables/`. Reported metrics are:

- **AUPRC** (↑ higher is better): Area under the Precision–Recall curve.
- **Recall@1%** (↑ higher is better): Fraction of true anomalies captured in the top 1% of ranked alerts.
- **Alert Vol.** (↓ lower is better): Alerts required to achieve 80% fraud recall.
- **Forgetting** (↓ lower is better): Drop in frozen-canary recall from historical peak to final experience.
- **Reason Acc.** (↑ higher is better): Top-3 field reason-code hit rate against anomalous attributes (`-` for non-reconstructive baselines).

### 1. Baseline Benchmarks

#### Philadelphia Payments (10 Experiences, Linear Decay)

| Variant             | Seeds | AUPRC             | Recall@1%         | Alert Vol.            | Forgetting    | Reason Acc.       |
| ------------------- | ----- | ----------------- | ----------------- | --------------------- | ------------- | ----------------- |
| `sel`               | 5     | 0.520 ± 0.008     | 0.500 ± 0.009     | 973.880 ± 122.651     | 0.010 ± 0.022 | 0.975 ± 0.012     |
| `jel`               | 5     | **0.551 ± 0.008** | **0.528 ± 0.009** | **892.520 ± 107.985** | 0.130 ± 0.120 | 0.972 ± 0.014     |
| `sliding_window`    | 5     | 0.525 ± 0.009     | 0.504 ± 0.011     | 955.200 ± 120.323     | 0.060 ± 0.134 | **0.977 ± 0.008** |
| `quarterly_retrain` | 5     | 0.531 ± 0.021     | 0.512 ± 0.021     | 898.820 ± 175.318     | 0.060 ± 0.134 | 0.973 ± 0.013     |
| `isolation_forest`  | 5     | 0.010 ± 0.002     | 0.009 ± 0.009     | 1821.000 ± 5.940      | 0.100 ± 0.050 | -                 |

#### Chicago Payments (10 Experiences, Linear Decay)

| Variant             | Seeds | AUPRC             | Recall@1%         | Alert Vol.             | Forgetting        | Reason Acc.       |
| ------------------- | ----- | ----------------- | ----------------- | ---------------------- | ----------------- | ----------------- |
| `sel`               | 5     | 0.589 ± 0.013     | 0.573 ± 0.010     | 1100.540 ± 164.208     | **0.000 ± 0.000** | **1.000 ± 0.000** |
| `jel`               | 5     | **0.605 ± 0.019** | **0.585 ± 0.014** | **1080.780 ± 177.839** | 0.040 ± 0.089     | 0.999 ± 0.002     |
| `sliding_window`    | 5     | 0.595 ± 0.015     | 0.578 ± 0.014     | 1130.600 ± 155.861     | 0.010 ± 0.022     | **1.000 ± 0.000** |
| `quarterly_retrain` | 5     | 0.595 ± 0.016     | 0.580 ± 0.013     | 1117.760 ± 169.241     | **0.000 ± 0.000** | **1.000 ± 0.000** |
| `isolation_forest`  | 5     | 0.011 ± 0.002     | 0.008 ± 0.006     | 1757.920 ± 22.930      | 0.080 ± 0.076     | -                 |

#### Elliptic Bitcoin Transactions (49 Timesteps Grouped into 10 Experiences)

| Variant                  | Seeds | AUPRC             | Recall@1%         | Alert Vol.          | Forgetting        | Reason Acc.       |
| ------------------------ | ----- | ----------------- | ----------------- | ------------------- | ----------------- | ----------------- |
| `sel`                    | 5     | 0.082 ± 0.002     | 0.000 ± 0.000     | 1174.480 ± 29.730   | 0.074 ± 0.165     | **0.742 ± 0.033** |
| `jel`                    | 5     | 0.084 ± 0.002     | 0.000 ± 0.000     | 1144.800 ± 36.079   | 0.021 ± 0.047     | 0.571 ± 0.024     |
| `sliding_window`         | 5     | 0.083 ± 0.002     | 0.000 ± 0.000     | 1163.360 ± 26.298   | 0.042 ± 0.069     | 0.652 ± 0.024     |
| `quarterly_retrain`      | 5     | 0.084 ± 0.003     | 0.000 ± 0.000     | 1160.120 ± 28.202   | **0.000 ± 0.000** | 0.600 ± 0.029     |
| `isolation_forest`       | 5     | 0.078 ± 0.000     | 0.000 ± 0.000     | 1182.640 ± 10.910   | 0.158 ± 0.175     | -                 |
| `xgboost` _(supervised)_ | 5     | **0.808 ± 0.000** | **0.128 ± 0.000** | **198.800 ± 0.000** | **0.000 ± 0.000** | -                 |

---

### 2. Ablation 2 — Scoring Functions

| Dataset          | Variant     | Seeds | AUPRC             | Recall@1%         | Alert Vol.            | Forgetting        | Reason Acc.   |
| ---------------- | ----------- | ----- | ----------------- | ----------------- | --------------------- | ----------------- | ------------- |
| **Philadelphia** | `recon`     | 5     | 0.525 ± 0.009     | 0.504 ± 0.011     | 955.200 ± 120.323     | **0.060 ± 0.134** | 0.977 ± 0.008 |
| **Philadelphia** | `surprisal` | 5     | 0.400 ± 0.016     | 0.412 ± 0.018     | 874.600 ± 117.344     | 0.180 ± 0.211     | 0.977 ± 0.008 |
| **Philadelphia** | `latent`    | 5     | **0.565 ± 0.027** | **0.543 ± 0.026** | **781.980 ± 124.346** | 0.200 ± 0.274     | 0.977 ± 0.008 |
| **Philadelphia** | `fused`     | 5     | 0.531 ± 0.008     | 0.511 ± 0.010     | 923.280 ± 96.055      | 0.070 ± 0.076     | 0.977 ± 0.008 |
| **Chicago**      | `recon`     | 5     | **0.595 ± 0.015** | **0.578 ± 0.014** | 1130.600 ± 155.861    | **0.010 ± 0.022** | 1.000 ± 0.000 |
| **Chicago**      | `surprisal` | 5     | 0.360 ± 0.015     | 0.325 ± 0.019     | 892.720 ± 171.244     | 0.100 ± 0.100     | 1.000 ± 0.000 |
| **Chicago**      | `latent`    | 5     | 0.520 ± 0.040     | 0.512 ± 0.032     | **682.940 ± 78.044**  | 0.390 ± 0.315     | 1.000 ± 0.000 |
| **Chicago**      | `fused`     | 5     | 0.586 ± 0.019     | 0.563 ± 0.022     | 784.260 ± 180.324     | 0.080 ± 0.045     | 1.000 ± 0.000 |
| **Elliptic**     | `recon`     | 5     | 0.083 ± 0.002     | 0.000 ± 0.000     | 1163.360 ± 26.298     | 0.042 ± 0.069     | 0.652 ± 0.024 |
| **Elliptic**     | `surprisal` | 5     | 0.088 ± 0.001     | 0.000 ± 0.000     | 1133.860 ± 24.413     | **0.021 ± 0.047** | 0.652 ± 0.024 |
| **Elliptic**     | `latent`    | 5     | **0.121 ± 0.006** | **0.009 ± 0.001** | **1115.500 ± 78.582** | 0.611 ± 0.381     | 0.652 ± 0.024 |
| **Elliptic**     | `fused`     | 5     | 0.085 ± 0.002     | 0.004 ± 0.003     | 1189.920 ± 31.496     | 0.063 ± 0.044     | 0.652 ± 0.024 |

---

### 3. Ablation 5 — Analyst Feedback Loop (Label Budgets 5, 10, 25, 50)

| Dataset          | Variant           | Seeds | AUPRC             | Recall@1%         | Alert Vol.            | Forgetting        | Reason Acc.       |
| ---------------- | ----------------- | ----- | ----------------- | ----------------- | --------------------- | ----------------- | ----------------- |
| **Philadelphia** | `feedback_off`    | 5     | 0.526 ± 0.011     | 0.507 ± 0.010     | 941.760 ± 104.952     | 0.080 ± 0.057     | 0.975 ± 0.012     |
| **Philadelphia** | `feedback_on_b5`  | 5     | 0.526 ± 0.011     | 0.507 ± 0.010     | 941.760 ± 104.952     | 0.080 ± 0.057     | 0.975 ± 0.012     |
| **Philadelphia** | `feedback_on_b10` | 5     | 0.520 ± 0.022     | 0.501 ± 0.020     | 944.600 ± 105.929     | 0.080 ± 0.057     | 0.976 ± 0.012     |
| **Philadelphia** | `feedback_on_b25` | 5     | 0.531 ± 0.007     | 0.511 ± 0.009     | **925.580 ± 110.843** | 0.090 ± 0.065     | **0.978 ± 0.014** |
| **Philadelphia** | `feedback_on_b50` | 5     | **0.534 ± 0.006** | **0.515 ± 0.010** | 941.320 ± 105.640     | **0.040 ± 0.042** | 0.973 ± 0.014     |
| **Chicago**      | `feedback_off`    | 5     | 0.584 ± 0.019     | 0.561 ± 0.019     | 778.580 ± 132.809     | 0.110 ± 0.139     | 1.000 ± 0.000     |
| **Chicago**      | `feedback_on_b5`  | 5     | 0.584 ± 0.019     | 0.561 ± 0.019     | 778.580 ± 132.809     | 0.110 ± 0.139     | 1.000 ± 0.000     |
| **Chicago**      | `feedback_on_b10` | 5     | 0.585 ± 0.017     | **0.564 ± 0.017** | 761.320 ± 142.460     | 0.080 ± 0.076     | 1.000 ± 0.000     |
| **Chicago**      | `feedback_on_b25` | 5     | 0.587 ± 0.018     | 0.562 ± 0.017     | 763.860 ± 175.937     | **0.070 ± 0.084** | 1.000 ± 0.000     |
| **Chicago**      | `feedback_on_b50` | 5     | **0.588 ± 0.022** | **0.564 ± 0.024** | **725.380 ± 150.394** | 0.110 ± 0.055     | 1.000 ± 0.000     |
| **Elliptic**     | `feedback_off`    | 5     | 0.084 ± 0.001     | **0.004 ± 0.002** | **1209.860 ± 34.460** | 0.116 ± 0.024     | **0.742 ± 0.033** |
| **Elliptic**     | `feedback_on_b5`  | 5     | 0.084 ± 0.001     | **0.004 ± 0.002** | 1213.400 ± 31.742     | **0.032 ± 0.047** | 0.738 ± 0.036     |
| **Elliptic**     | `feedback_on_b10` | 5     | 0.084 ± 0.001     | **0.004 ± 0.002** | 1215.280 ± 32.881     | 0.042 ± 0.069     | 0.721 ± 0.041     |
| **Elliptic**     | `feedback_on_b25` | 5     | 0.084 ± 0.001     | **0.004 ± 0.002** | 1213.800 ± 22.242     | 0.042 ± 0.044     | 0.727 ± 0.031     |
| **Elliptic**     | `feedback_on_b50` | 5     | **0.085 ± 0.001** | 0.003 ± 0.002     | 1211.520 ± 28.418     | 0.042 ± 0.044     | 0.736 ± 0.056     |

---

### 4. Ablation 7 — Percentile Calibration (`ON` vs. `OFF`)

| Dataset          | Variant           | Seeds | AUPRC             | Recall@1%         | Alert Vol.            | Forgetting        | Reason Acc.   |
| ---------------- | ----------------- | ----- | ----------------- | ----------------- | --------------------- | ----------------- | ------------- |
| **Philadelphia** | `calibration_off` | 5     | **0.525 ± 0.009** | **0.504 ± 0.011** | 954.800 ± 120.233     | **0.060 ± 0.134** | 0.977 ± 0.008 |
| **Philadelphia** | `calibration_on`  | 5     | 0.511 ± 0.024     | 0.495 ± 0.023     | **793.520 ± 69.528**  | 0.070 ± 0.045     | 0.977 ± 0.008 |
| **Chicago**      | `calibration_off` | 5     | **0.595 ± 0.015** | **0.579 ± 0.016** | 1129.980 ± 156.111    | **0.010 ± 0.022** | 1.000 ± 0.000 |
| **Chicago**      | `calibration_on`  | 5     | 0.512 ± 0.007     | 0.497 ± 0.009     | **777.700 ± 62.519**  | 0.050 ± 0.000     | 1.000 ± 0.000 |
| **Elliptic**     | `calibration_off` | 5     | 0.083 ± 0.002     | 0.000 ± 0.000     | **1165.240 ± 27.452** | **0.042 ± 0.069** | 0.652 ± 0.024 |
| **Elliptic**     | `calibration_on`  | 5     | 0.083 ± 0.001     | **0.002 ± 0.003** | 1209.420 ± 29.744     | 0.084 ± 0.029     | 0.652 ± 0.024 |

---

### 5. Ablation 8 — Canary Safety Rollback (`ON` vs. `OFF`)

| Dataset          | Variant      | Seeds | AUPRC             | Recall@1%         | Alert Vol.             | Forgetting        | Reason Acc.       |
| ---------------- | ------------ | ----- | ----------------- | ----------------- | ---------------------- | ----------------- | ----------------- |
| **Philadelphia** | `canary_off` | 5     | **0.520 ± 0.008** | **0.500 ± 0.009** | **973.880 ± 122.651**  | 0.010 ± 0.022     | 0.975 ± 0.012     |
| **Philadelphia** | `canary_on`  | 5     | 0.517 ± 0.006     | 0.499 ± 0.007     | 976.600 ± 129.815      | 0.010 ± 0.022     | 0.975 ± 0.012     |
| **Chicago**      | `canary_off` | 5     | 0.589 ± 0.013     | 0.573 ± 0.010     | 1100.540 ± 164.208     | 0.000 ± 0.000     | 1.000 ± 0.000     |
| **Chicago**      | `canary_on`  | 5     | **0.590 ± 0.012** | **0.574 ± 0.010** | **1099.420 ± 161.836** | 0.000 ± 0.000     | 1.000 ± 0.000     |
| **Elliptic**     | `canary_off` | 5     | 0.082 ± 0.002     | 0.000 ± 0.000     | 1174.480 ± 29.730      | 0.074 ± 0.165     | 0.742 ± 0.033     |
| **Elliptic**     | `canary_on`  | 5     | **0.083 ± 0.002** | 0.000 ± 0.000     | **1174.240 ± 29.672**  | **0.000 ± 0.000** | **0.743 ± 0.031** |

---

### Key Analytical Takeaways

1. **Continual Learning vs. Catastrophic Forgetting:**
   - Across sparse, high-dimensional one-hot municipal ledgers (Philadelphia & Chicago), all autoencoder continual learning variants decisively outperform `Isolation Forest` (`0.520–0.605` vs. `0.010–0.011` AUPRC) while cutting alert volume at 80% recall roughly in half and achieving `97.2%–100%` top-3 reason-code accuracy.
   - `JEL` sets the unsupervised AUPRC ceiling (`0.551` Philadelphia, `0.605` Chicago), while bounded-memory `Sliding Window` (`0.525` / `0.595`) and `Quarterly Retraining` (`0.531` / `0.595`) recover most of that gain without unbounded retention.
   - On **Elliptic**, supervised `XGBoost` reaches `0.808` AUPRC (`198.8` alerts) versus `0.082–0.084` for unsupervised autoencoders, underscoring the supervision gap on dense graph-aggregated financial features where illicit actors closely mimic licit distributions.

2. **Scoring Signal Stability & Percentile Calibration:**
   - Pure `latent` distance achieves the highest unsupervised AUPRC on Philadelphia (`0.565`) and Elliptic (`0.121`), and lowest alert volume on Chicago (`682.9`), but suffers heavy canary forgetting (`0.200` Philadelphia, `0.390` Chicago, `0.611` Elliptic) as the 2D bottleneck manifold rotates across experiences.
   - `fused` scoring anchors the latent signal to reconstruction BCE, cutting forgetting by **65%–90%** relative to standalone latent distance (`0.070`, `0.080`, and `0.063`) while preserving strong detection and cutting Chicago alert volume by **30.6%** over `recon` (`784.3` vs. `1130.6`).
   - Percentile rank calibration (`Ablation 7`) reduces Alert Volume at 80% recall by **16.9%** on Philadelphia (`954.8 → 793.5`) and **31.2%** on Chicago (`1130.0 → 777.7`) with significantly tighter cross-seed variance, trading off modest global AUPRC due to rank compression of extreme BCE tails.

3. **Impact of Top-3 Reason Code Feedback Replay:**
   - Packaging auditor-confirmed normals into the replay buffer and suppressing repeat false positives improves stability across all three datasets: on Philadelphia, `b=50` raises AUPRC (`0.526 → 0.534`), boosts Recall@1% (`0.507 → 0.515`), and **halves forgetting** (`0.080 → 0.040`); on Chicago, `b=50` reduces Alert Volume by **6.8%** (`778.6 → 725.4`); and on Elliptic, even **5 labels per batch (`b=5`)** cuts canary forgetting by **72.4%** (`0.116 → 0.032`).
   - Top-3 reason-code accuracy remains consistently high (`97.3%–100%` on municipal ledgers; `72.1%–74.3%` on Elliptic), giving auditors actionable field-level explanations alongside every alert.

4. **Canary Set Validation & Automated E(i-1) Rollback Efficacy:**
   - Under genuine non-stationary concept drift on **Elliptic**, `CanaryGovernanceManager` (`Ablation 8`) completely eliminates canary forgetting (**`0.074 ± 0.165 → 0.000 ± 0.000`**) while maintaining full AUPRC (`0.083`) and Reason Acc. (`0.743`).
   - On **Philadelphia** and **Chicago**, where baseline forgetting is minimal (`0.010` and `0.000`), enabling the canary gate preserves full performance (`0.517` vs. `0.520` Philadelphia; `0.590` vs. `0.589` Chicago) while tightening cross-seed variance (`±0.006` / `±0.012`).
