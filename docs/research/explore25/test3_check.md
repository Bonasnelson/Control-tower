# Test 3: results (pre-registered: docs/design/test3_prereg.md; run dir clean_test2)

Seeds 20-27 (n = 8), fresh anomalies per seed, label-free vocabulary cap. Primary metric: AUPRC over the experiences with known fraud, computed from the saved scores.

## Primary tests (one-sided exact sign-flip, Holm over 4 tests, alpha 0.05)

| City | Hyp. | Comparison | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |
|---|---|---|---|---|---|---|---|---|---|
| philadelphia | H8 | F3 vs FPF | +0.039 | [+0.021, +0.060] | 1.29 | 8/8 | 0.0039 | 0.0156 | yes |
| philadelphia | H9 | F4 vs F3 | +0.035 | [+0.028, +0.041] | 3.36 | 8/8 | 0.0039 | 0.0156 | yes |
| chicago | H8 | F3 vs FPF | +0.098 | [+0.084, +0.110] | 4.93 | 8/8 | 0.0039 | 0.0156 | yes |
| chicago | H9 | F4 vs F3 | +0.009 | [+0.002, +0.014] | 0.97 | 7/8 | 0.0195 | 0.0195 | yes |

## Secondary (descriptive, mean ± std over seeds)

IF's gain acts through the global anomalies, whose injection (never-seen values, amounts 2-5x the 99.9% quantile) is what a frequency-feature forest isolates; see AP global vs AP local. † uses the simulated analyst's verdicts on past alerts.

### Philadelphia

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.765 ± 0.034 | 0.46 ± 0.05 | 0.592 ± 0.044 | 0.781 ± 0.057 | 26.9 ± 2.8 |
| Week 4 system + EWC (F) | 0.740 ± 0.046 | 0.61 ± 0.13 | 0.657 ± 0.063 | 0.685 ± 0.074 | 19.8 ± 0.6 |
| F + [UNK] prior (U) | 0.751 ± 0.038 | 0.57 ± 0.12 | 0.626 ± 0.040 | 0.739 ± 0.059 | 20.9 ± 2.3 |
| Isolation Forest (label-free) (IF) | 0.258 ± 0.048 | 22.88 ± 4.20 | 0.473 ± 0.093 | 0.011 ± 0.004 | 0.0 ± 0.0 |
| Fisher(P, F) (test 2) (FPF) | 0.833 ± 0.029 | 0.35 ± 0.02 | 0.724 ± 0.057 | 0.809 ± 0.039 | 46.7 ± 3.3 |
| Fisher(P, F, IF) (F3) | 0.872 ± 0.022 | 0.30 ± 0.02 | 0.952 ± 0.019 | 0.670 ± 0.049 | 46.7 ± 3.3 |
| Fisher(P, F, U, IF) (F4) | 0.907 ± 0.016 | 0.28 ± 0.02 | 0.946 ± 0.018 | 0.782 ± 0.029 | 67.6 ± 5.6 |
| Learned weights (P, F, U, IF) † (LW4) | 0.902 ± 0.019 | 0.28 ± 0.02 | 0.946 ± 0.025 | 0.766 ± 0.045 | 67.6 ± 5.6 |

Alert threshold, mean per experience with fraud (top 1 % vs SPOT q = 0.005):

| Arm | Top-1% alerts | recall | precision | SPOT alerts | recall | precision |
|---|---|---|---|---|---|---|
| FPF | 70.6 | 0.963 | 0.292 | 33.7 | 0.894 | 0.556 |
| F3 | 70.6 | 0.969 | 0.294 | 33.7 | 0.909 | 0.566 |
| F4 | 70.6 | 0.977 | 0.296 | 32.6 | 0.935 | 0.601 |

### Chicago

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.676 ± 0.047 | 1.74 ± 0.72 | 0.432 ± 0.081 | 0.817 ± 0.055 | 20.6 ± 1.3 |
| Week 4 system + EWC (F) | 0.662 ± 0.055 | 1.56 ± 0.59 | 0.463 ± 0.094 | 0.733 ± 0.065 | 15.6 ± 0.7 |
| F + [UNK] prior (U) | 0.713 ± 0.066 | 1.20 ± 0.78 | 0.572 ± 0.118 | 0.741 ± 0.059 | 16.7 ± 2.2 |
| Isolation Forest (label-free) (IF) | 0.464 ± 0.018 | 20.83 ± 3.62 | 0.892 ± 0.032 | 0.008 ± 0.002 | 0.0 ± 0.0 |
| Fisher(P, F) (test 2) (FPF) | 0.770 ± 0.030 | 0.76 ± 0.30 | 0.574 ± 0.067 | 0.869 ± 0.044 | 36.1 ± 2.0 |
| Fisher(P, F, IF) (F3) | 0.868 ± 0.015 | 0.35 ± 0.03 | 0.848 ± 0.036 | 0.790 ± 0.037 | 36.1 ± 2.0 |
| Fisher(P, F, U, IF) (F4) | 0.877 ± 0.021 | 0.32 ± 0.02 | 0.828 ± 0.048 | 0.843 ± 0.040 | 52.8 ± 4.1 |
| Learned weights (P, F, U, IF) † (LW4) | 0.880 ± 0.018 | 0.33 ± 0.02 | 0.856 ± 0.039 | 0.807 ± 0.037 | 52.8 ± 4.1 |

Alert threshold, mean per experience with fraud (top 1 % vs SPOT q = 0.005):

| Arm | Top-1% alerts | recall | precision | SPOT alerts | recall | precision |
|---|---|---|---|---|---|---|
| FPF | 64.1 | 0.850 | 0.286 | 29.1 | 0.786 | 0.582 |
| F3 | 64.1 | 0.945 | 0.319 | 30.7 | 0.884 | 0.610 |
| F4 | 64.1 | 0.939 | 0.316 | 30.3 | 0.883 | 0.624 |

