# Test 4 (small): results (pre-registered: docs/design/test4_prereg.md; run dir clean_test2)

Seeds 20-27 x 2 cities = 16 units, fresh anomalies per seed, label-free vocabulary cap. Metric: AV@80 (% of records alerted to catch 80% of the known fraud), mean over the experiences with fraud.

## Primary tests (one-sided exact sign-flip on log ratios, Holm over 2 tests, alpha 0.05)

| Hyp. | Claim | Geo. mean ratio | 95% CI | d_z | Units in favour | p | p (Holm) | Supported |
|---|---|---|---|---|---|---|---|---|
| H10 | AV F4 / AV P < 0.8 | 0.353 | [0.257, 0.476] | 1.24 | 16/16 | 0.0000 | 0.0000 | yes |
| H11 | AV F4 / AV C4 < 1.0 | 0.824 | [0.742, 0.907] | 0.90 | 14/16 | 0.0003 | 0.0003 | yes |

## Per city (descriptive; not tested separately)

| Hyp. | City | Geo. mean ratio | Seeds in favour |
|---|---|---|---|
| H10 | philadelphia | 0.619 | 8/8 |
| H10 | chicago | 0.201 | 8/8 |
| H11 | philadelphia | 0.969 | 6/8 |
| H11 | chicago | 0.700 | 8/8 |

## Arms (descriptive, mean ± std over seeds)

### Philadelphia

| Arm | AUPRC | AV@80 (%) | AP global | AP local |
|---|---|---|---|---|
| Periodic retraining (P) | 0.765 ± 0.034 | 0.46 ± 0.05 | 0.592 ± 0.044 | 0.781 ± 0.057 |
| Periodic retraining, model seed + 1000 (P') (Pb) | 0.745 ± 0.034 | 0.51 ± 0.05 | 0.553 ± 0.063 | 0.772 ± 0.046 |
| Week 4 system + EWC (F) | 0.740 ± 0.046 | 0.61 ± 0.13 | 0.657 ± 0.063 | 0.685 ± 0.074 |
| F + [UNK] prior (U) | 0.751 ± 0.038 | 0.57 ± 0.12 | 0.626 ± 0.040 | 0.739 ± 0.059 |
| Periodic retraining + [UNK] prior (P_U) (PU) | 0.764 ± 0.045 | 0.46 ± 0.07 | 0.545 ± 0.095 | 0.800 ± 0.045 |
| Isolation Forest (label-free) (IF) | 0.258 ± 0.048 | 22.88 ± 4.20 | 0.473 ± 0.093 | 0.011 ± 0.004 |
| Fisher(P, F, U, IF): final detector (F4) | 0.907 ± 0.016 | 0.28 ± 0.02 | 0.946 ± 0.018 | 0.782 ± 0.029 |
| Fisher(P, P', P_U, IF): matched control (C4) | 0.880 ± 0.029 | 0.29 ± 0.01 | 0.906 ± 0.040 | 0.748 ± 0.053 |
| Fisher(P, P', IF) (C3) | 0.854 ± 0.033 | 0.30 ± 0.02 | 0.923 ± 0.035 | 0.650 ± 0.065 |

### Chicago

| Arm | AUPRC | AV@80 (%) | AP global | AP local |
|---|---|---|---|---|
| Periodic retraining (P) | 0.676 ± 0.047 | 1.74 ± 0.72 | 0.432 ± 0.081 | 0.817 ± 0.055 |
| Periodic retraining, model seed + 1000 (P') (Pb) | 0.665 ± 0.036 | 2.01 ± 0.59 | 0.411 ± 0.082 | 0.813 ± 0.065 |
| Week 4 system + EWC (F) | 0.662 ± 0.055 | 1.56 ± 0.59 | 0.463 ± 0.094 | 0.733 ± 0.065 |
| F + [UNK] prior (U) | 0.713 ± 0.066 | 1.20 ± 0.78 | 0.572 ± 0.118 | 0.741 ± 0.059 |
| Periodic retraining + [UNK] prior (P_U) (PU) | 0.704 ± 0.052 | 2.69 ± 1.52 | 0.482 ± 0.071 | 0.842 ± 0.057 |
| Isolation Forest (label-free) (IF) | 0.464 ± 0.018 | 20.83 ± 3.62 | 0.892 ± 0.032 | 0.008 ± 0.002 |
| Fisher(P, F, U, IF): final detector (F4) | 0.877 ± 0.021 | 0.32 ± 0.02 | 0.828 ± 0.048 | 0.843 ± 0.040 |
| Fisher(P, P', P_U, IF): matched control (C4) | 0.812 ± 0.035 | 0.47 ± 0.09 | 0.721 ± 0.062 | 0.811 ± 0.064 |
| Fisher(P, P', IF) (C3) | 0.830 ± 0.033 | 0.38 ± 0.02 | 0.789 ± 0.052 | 0.758 ± 0.066 |

