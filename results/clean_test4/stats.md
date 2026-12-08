# Test 4 (small): results (pre-registered: docs/design/test4_prereg.md; run dir clean_test4)

Seeds 36-39 x 2 cities = 8 units, fresh anomalies per seed, label-free vocabulary cap. Metric: AV@80 (% of records alerted to catch 80% of the known fraud), mean over the experiences with fraud.

## Primary tests (one-sided exact sign-flip on log ratios, Holm over 2 tests, alpha 0.05)

| Hyp. | Claim | Geo. mean ratio | 95% CI | d_z | Units in favour | p | p (Holm) | Supported |
|---|---|---|---|---|---|---|---|---|
| H10 | AV F4 / AV P < 0.8 | 0.269 | [0.161, 0.444] | 1.40 | 8/8 | 0.0039 | 0.0078 | yes |
| H11 | AV F4 / AV C4 < 1.0 | 0.768 | [0.660, 0.880] | 1.18 | 8/8 | 0.0039 | 0.0078 | yes |

## Per city (descriptive; not tested separately)

| Hyp. | City | Geo. mean ratio | Seeds in favour |
|---|---|---|---|
| H10 | philadelphia | 0.539 | 4/4 |
| H10 | chicago | 0.134 | 4/4 |
| H11 | philadelphia | 0.899 | 4/4 |
| H11 | chicago | 0.656 | 4/4 |

## Arms (descriptive, mean ± std over seeds)

### Philadelphia

| Arm | AUPRC | AV@80 (%) | AP global | AP local |
|---|---|---|---|---|
| Periodic retraining (P) | 0.752 ± 0.030 | 0.50 ± 0.06 | 0.535 ± 0.052 | 0.793 ± 0.035 |
| Periodic retraining, model seed + 1000 (P') (Pb) | 0.743 ± 0.037 | 0.50 ± 0.06 | 0.522 ± 0.013 | 0.770 ± 0.088 |
| Week 4 system + EWC (F) | 0.763 ± 0.027 | 0.45 ± 0.08 | 0.643 ± 0.037 | 0.733 ± 0.069 |
| F + [UNK] prior (U) | 0.749 ± 0.044 | 0.75 ± 0.28 | 0.633 ± 0.074 | 0.747 ± 0.026 |
| Periodic retraining + [UNK] prior (P_U) (PU) | 0.767 ± 0.017 | 0.49 ± 0.07 | 0.538 ± 0.030 | 0.819 ± 0.038 |
| Isolation Forest (label-free) (IF) | 0.220 ± 0.035 | 20.89 ± 3.90 | 0.401 ± 0.056 | 0.010 ± 0.007 |
| Fisher(P, F, U, IF): final detector (F4) | 0.925 ± 0.012 | 0.27 ± 0.01 | 0.951 ± 0.011 | 0.825 ± 0.034 |
| Fisher(P, P', P_U, IF): matched control (C4) | 0.900 ± 0.030 | 0.30 ± 0.03 | 0.917 ± 0.025 | 0.782 ± 0.063 |
| Fisher(P, P', IF) (C3) | 0.867 ± 0.029 | 0.31 ± 0.03 | 0.936 ± 0.019 | 0.662 ± 0.058 |

### Chicago

| Arm | AUPRC | AV@80 (%) | AP global | AP local |
|---|---|---|---|---|
| Periodic retraining (P) | 0.643 ± 0.036 | 3.05 ± 1.73 | 0.389 ± 0.053 | 0.796 ± 0.032 |
| Periodic retraining, model seed + 1000 (P') (Pb) | 0.658 ± 0.020 | 2.32 ± 0.50 | 0.390 ± 0.050 | 0.821 ± 0.024 |
| Week 4 system + EWC (F) | 0.678 ± 0.032 | 2.37 ± 0.80 | 0.503 ± 0.083 | 0.728 ± 0.035 |
| F + [UNK] prior (U) | 0.646 ± 0.069 | 2.53 ± 0.79 | 0.465 ± 0.080 | 0.708 ± 0.075 |
| Periodic retraining + [UNK] prior (P_U) (PU) | 0.685 ± 0.026 | 2.65 ± 0.81 | 0.422 ± 0.052 | 0.854 ± 0.032 |
| Isolation Forest (label-free) (IF) | 0.466 ± 0.007 | 18.58 ± 2.45 | 0.893 ± 0.012 | 0.012 ± 0.008 |
| Fisher(P, F, U, IF): final detector (F4) | 0.871 ± 0.023 | 0.37 ± 0.06 | 0.804 ± 0.033 | 0.854 ± 0.033 |
| Fisher(P, P', P_U, IF): matched control (C4) | 0.798 ± 0.028 | 0.57 ± 0.09 | 0.680 ± 0.050 | 0.819 ± 0.029 |
| Fisher(P, P', IF) (C3) | 0.817 ± 0.023 | 0.41 ± 0.05 | 0.757 ± 0.034 | 0.755 ± 0.030 |

