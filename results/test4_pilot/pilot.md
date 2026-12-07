# Test 4 pilot: design data only (pre-registered: docs/design/test4_pilot_prereg.md)

Seeds 20-27 (opened in test 2). d_i = log(AV80_F4 / AV80_C4), C4 = Fisher(P, P', P_U, IF).

| City | geo. ratio F4/C4 | d_z | d_z shrunk | seeds F4 better |
|---|---|---|---|---|
| philadelphia | 0.969 | 0.67 | 0.60 | 6/8 |
| chicago | 0.700 | 1.89 | 1.68 | 8/8 |

**d\* = 0.60 → test 4 uses 24 fresh seeds; H11 confirmatory.**

Arm means (descriptive):

| City | Arm | AUPRC | AV@80 (%) | AP global | AP local |
|---|---|---|---|---|---|
| chicago | C3 | 0.830 | 0.38 | 0.79 | 0.76 |
| chicago | C4 | 0.812 | 0.47 | 0.72 | 0.81 |
| chicago | F | 0.662 | 1.56 | 0.46 | 0.73 |
| chicago | F4 | 0.877 | 0.32 | 0.83 | 0.84 |
| chicago | IF | 0.464 | 20.83 | 0.89 | 0.01 |
| chicago | P | 0.676 | 1.74 | 0.43 | 0.82 |
| chicago | PU | 0.704 | 2.69 | 0.48 | 0.84 |
| chicago | Pb | 0.665 | 2.01 | 0.41 | 0.81 |
| chicago | U | 0.713 | 1.20 | 0.57 | 0.74 |
| philadelphia | C3 | 0.854 | 0.30 | 0.92 | 0.65 |
| philadelphia | C4 | 0.880 | 0.29 | 0.91 | 0.75 |
| philadelphia | F | 0.740 | 0.61 | 0.66 | 0.69 |
| philadelphia | F4 | 0.907 | 0.28 | 0.95 | 0.78 |
| philadelphia | IF | 0.258 | 22.88 | 0.47 | 0.01 |
| philadelphia | P | 0.765 | 0.46 | 0.59 | 0.78 |
| philadelphia | PU | 0.764 | 0.46 | 0.55 | 0.80 |
| philadelphia | Pb | 0.745 | 0.51 | 0.55 | 0.77 |
| philadelphia | U | 0.751 | 0.57 | 0.63 | 0.74 |
