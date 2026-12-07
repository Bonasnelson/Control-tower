# Test 3: results (pre-registered: docs/design/test3_prereg.md; run dir clean_test3)

Seeds 28-35 (n = 8), fresh anomalies per seed, label-free vocabulary cap. Primary metric: AUPRC over the experiences with known fraud, computed from the saved scores.

## Primary tests (one-sided exact sign-flip, Holm over 4 tests, alpha 0.05)

| City | Hyp. | Comparison | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |
|---|---|---|---|---|---|---|---|---|---|
| philadelphia | H8 | F3 vs FPF | +0.050 | [+0.033, +0.065] | 2.06 | 8/8 | 0.0039 | 0.0156 | yes |
| philadelphia | H9 | F4 vs F3 | +0.035 | [+0.029, +0.042] | 3.59 | 8/8 | 0.0039 | 0.0156 | yes |
| chicago | H8 | F3 vs FPF | +0.089 | [+0.073, +0.104] | 3.70 | 8/8 | 0.0039 | 0.0156 | yes |
| chicago | H9 | F4 vs F3 | +0.001 | [-0.008, +0.009] | 0.10 | 6/8 | 0.3945 | 0.3945 | no |

## Secondary (descriptive, mean ± std over seeds)

IF's gain acts through the global anomalies, whose injection (never-seen values, amounts 2-5x the 99.9% quantile) is what a frequency-feature forest isolates; see AP global vs AP local. † uses the simulated analyst's verdicts on past alerts.

### Philadelphia

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.752 ± 0.045 | 0.48 ± 0.06 | 0.529 ± 0.076 | 0.796 ± 0.048 | 26.9 ± 3.8 |
| Week 4 system + EWC (F) | 0.750 ± 0.053 | 0.70 ± 0.33 | 0.629 ± 0.089 | 0.734 ± 0.033 | 18.1 ± 2.1 |
| F + [UNK] prior (U) | 0.756 ± 0.029 | 0.60 ± 0.22 | 0.606 ± 0.036 | 0.775 ± 0.043 | 20.1 ± 3.4 |
| Isolation Forest (label-free) (IF) | 0.250 ± 0.020 | 22.59 ± 4.47 | 0.462 ± 0.043 | 0.010 ± 0.006 | 0.0 ± 0.0 |
| Fisher(P, F) (test 2) (FPF) | 0.836 ± 0.038 | 0.37 ± 0.06 | 0.698 ± 0.066 | 0.836 ± 0.038 | 45.0 ± 4.4 |
| Fisher(P, F, IF) (F3) | 0.887 ± 0.026 | 0.29 ± 0.02 | 0.952 ± 0.020 | 0.708 ± 0.055 | 45.0 ± 4.4 |
| Fisher(P, F, U, IF) (F4) | 0.922 ± 0.021 | 0.28 ± 0.01 | 0.943 ± 0.019 | 0.826 ± 0.045 | 65.1 ± 7.6 |
| Learned weights (P, F, U, IF) † (LW4) | 0.917 ± 0.024 | 0.28 ± 0.02 | 0.951 ± 0.017 | 0.800 ± 0.059 | 65.1 ± 7.6 |

Alert threshold, mean per experience with fraud (top 1 % vs SPOT q = 0.005):

| Arm | Top-1% alerts | recall | precision | SPOT alerts | recall | precision |
|---|---|---|---|---|---|---|
| FPF | 70.7 | 0.973 | 0.295 | 34.3 | 0.890 | 0.539 |
| F3 | 70.7 | 0.984 | 0.298 | 34.0 | 0.921 | 0.563 |
| F4 | 70.7 | 0.986 | 0.299 | 32.9 | 0.951 | 0.599 |

### Chicago

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.686 ± 0.032 | 1.97 ± 1.78 | 0.423 ± 0.046 | 0.836 ± 0.035 | 21.3 ± 3.3 |
| Week 4 system + EWC (F) | 0.724 ± 0.050 | 1.09 ± 0.67 | 0.579 ± 0.102 | 0.754 ± 0.048 | 14.0 ± 1.5 |
| F + [UNK] prior (U) | 0.704 ± 0.059 | 2.37 ± 3.14 | 0.550 ± 0.116 | 0.751 ± 0.054 | 16.1 ± 3.1 |
| Isolation Forest (label-free) (IF) | 0.472 ± 0.026 | 20.31 ± 1.89 | 0.906 ± 0.048 | 0.012 ± 0.008 | 0.0 ± 0.0 |
| Fisher(P, F) (test 2) (FPF) | 0.807 ± 0.035 | 0.69 ± 0.60 | 0.637 ± 0.076 | 0.886 ± 0.034 | 35.2 ± 3.4 |
| Fisher(P, F, IF) (F3) | 0.895 ± 0.021 | 0.32 ± 0.03 | 0.895 ± 0.040 | 0.807 ± 0.040 | 35.2 ± 3.4 |
| Fisher(P, F, U, IF) (F4) | 0.897 ± 0.029 | 0.33 ± 0.05 | 0.867 ± 0.062 | 0.859 ± 0.041 | 51.4 ± 6.4 |
| Learned weights (P, F, U, IF) † (LW4) | 0.902 ± 0.019 | 0.33 ± 0.04 | 0.895 ± 0.036 | 0.830 ± 0.025 | 51.4 ± 6.4 |

Alert threshold, mean per experience with fraud (top 1 % vs SPOT q = 0.005):

| Arm | Top-1% alerts | recall | precision | SPOT alerts | recall | precision |
|---|---|---|---|---|---|---|
| FPF | 64.3 | 0.876 | 0.294 | 29.6 | 0.824 | 0.598 |
| F3 | 64.3 | 0.966 | 0.325 | 31.3 | 0.902 | 0.621 |
| F4 | 64.3 | 0.949 | 0.319 | 30.5 | 0.895 | 0.626 |

