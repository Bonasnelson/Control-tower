# Test 2: results (pre-registered: docs/design/test2_prereg.md)

Seeds 20-27 (n = 8), fresh anomalies per seed, label-free vocabulary cap. Primary metric: AUPRC over the experiences with known fraud, computed from the saved scores.

## Primary tests (one-sided exact sign-flip, Holm over 8 tests, alpha 0.05)

| City | Hyp. | Comparison | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |
|---|---|---|---|---|---|---|---|---|---|
| philadelphia | H4 | FPF vs P | +0.068 | [+0.049, +0.088] | 2.32 | 8/8 | 0.0039 | 0.0312 | yes |
| philadelphia | H5 | FPF vs F | +0.093 | [+0.076, +0.110] | 3.60 | 8/8 | 0.0039 | 0.0312 | yes |
| philadelphia | H6 | FPF vs FPPb | +0.056 | [+0.044, +0.069] | 2.94 | 8/8 | 0.0039 | 0.0312 | yes |
| philadelphia | H7 | U vs F | +0.011 | [-0.012, +0.038] | 0.29 | 5/8 | 0.2305 | 0.2305 | no |
| chicago | H4 | FPF vs P | +0.094 | [+0.073, +0.116] | 2.80 | 8/8 | 0.0039 | 0.0312 | yes |
| chicago | H5 | FPF vs F | +0.108 | [+0.087, +0.129] | 3.31 | 8/8 | 0.0039 | 0.0312 | yes |
| chicago | H6 | FPF vs FPPb | +0.089 | [+0.073, +0.104] | 3.62 | 8/8 | 0.0039 | 0.0312 | yes |
| chicago | H7 | U vs F | +0.051 | [+0.023, +0.081] | 1.13 | 7/8 | 0.0117 | 0.0312 | yes |

## Secondary (descriptive, mean ± std over seeds)

\* uses the count scores `tail` and `oe_max`, which match how the anomalies are injected: secondary analysis only, not evidence for real fraud.

### Philadelphia

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.765 ± 0.034 | 0.46 ± 0.05 | 0.592 ± 0.044 | 0.781 ± 0.057 | 26.9 ± 2.8 |
| Periodic retraining, other model seed (Pb) | 0.745 ± 0.034 | 0.51 ± 0.05 | 0.553 ± 0.063 | 0.772 ± 0.046 | 26.9 ± 2.7 |
| Week 4 system + EWC (F) | 0.740 ± 0.046 | 0.61 ± 0.13 | 0.657 ± 0.063 | 0.685 ± 0.074 | 19.8 ± 0.6 |
| F + [UNK] prior (U) | 0.751 ± 0.038 | 0.57 ± 0.12 | 0.626 ± 0.040 | 0.739 ± 0.059 | 20.9 ± 2.3 |
| Fisher(P, F) (FPF) | 0.833 ± 0.029 | 0.35 ± 0.02 | 0.724 ± 0.057 | 0.809 ± 0.039 | 46.7 ± 3.3 |
| Fisher(P, Pb) (control) (FPPb) | 0.778 ± 0.028 | 0.45 ± 0.03 | 0.604 ± 0.047 | 0.801 ± 0.044 | 53.8 ± 5.4 |
| Fisher(P, U) (FPU) | 0.843 ± 0.023 | 0.34 ± 0.03 | 0.722 ± 0.028 | 0.835 ± 0.037 | 47.8 ± 5.0 |
| min-p(Fisher(P,F), tail, OE) * (MPF) | 0.812 ± 0.034 | 0.31 ± 0.01 | 0.707 ± 0.054 | 0.737 ± 0.050 | 46.7 ± 3.3 |
| min-p(P, tail, OE) * (MP) | 0.805 ± 0.033 | 0.31 ± 0.02 | 0.688 ± 0.054 | 0.740 ± 0.046 | 26.9 ± 2.8 |
| min-p(tail, OE), counts only * (MC) | 0.752 ± 0.032 | 0.36 ± 0.10 | 0.682 ± 0.049 | 0.630 ± 0.048 | 0.0 ± 0.0 |

### Chicago

| Arm | AUPRC | AV@80% | AP global | AP local | Train min |
|---|---|---|---|---|---|
| Periodic retraining (P) | 0.676 ± 0.047 | 1.74 ± 0.72 | 0.432 ± 0.081 | 0.817 ± 0.055 | 20.6 ± 1.3 |
| Periodic retraining, other model seed (Pb) | 0.665 ± 0.036 | 2.01 ± 0.59 | 0.411 ± 0.082 | 0.813 ± 0.065 | 20.7 ± 1.2 |
| Week 4 system + EWC (F) | 0.662 ± 0.055 | 1.56 ± 0.59 | 0.463 ± 0.094 | 0.733 ± 0.065 | 15.6 ± 0.7 |
| F + [UNK] prior (U) | 0.713 ± 0.066 | 1.20 ± 0.78 | 0.572 ± 0.118 | 0.741 ± 0.059 | 16.7 ± 2.2 |
| Fisher(P, F) (FPF) | 0.770 ± 0.030 | 0.76 ± 0.30 | 0.574 ± 0.067 | 0.869 ± 0.044 | 36.1 ± 2.0 |
| Fisher(P, Pb) (control) (FPPb) | 0.681 ± 0.036 | 1.54 ± 0.41 | 0.432 ± 0.078 | 0.826 ± 0.057 | 41.3 ± 2.5 |
| Fisher(P, U) (FPU) | 0.795 ± 0.040 | 0.62 ± 0.29 | 0.628 ± 0.086 | 0.877 ± 0.035 | 37.3 ± 3.5 |
| min-p(Fisher(P,F), tail, OE) * (MPF) | 0.899 ± 0.038 | 0.30 ± 0.02 | 0.855 ± 0.046 | 0.844 ± 0.054 | 36.1 ± 2.0 |
| min-p(P, tail, OE) * (MP) | 0.897 ± 0.041 | 0.31 ± 0.02 | 0.852 ± 0.052 | 0.843 ± 0.063 | 20.6 ± 1.3 |
| min-p(tail, OE), counts only * (MC) | 0.864 ± 0.043 | 0.31 ± 0.01 | 0.843 ± 0.050 | 0.776 ± 0.058 | 0.0 ± 0.0 |

