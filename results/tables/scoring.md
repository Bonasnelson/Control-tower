# Ablation 2: scoring function (AUPRC, AV@80% %)

| Scorer | Philadelphia AUPRC | Philadelphia AV@80% | Chicago AUPRC | Chicago AV@80% | Elliptic AUPRC | Elliptic AV@80% |
|---|---|---|---|---|---|---|
| Reconstruction error | 0.38 ± 0.04 | 2.7 ± 0.3 | 0.62 ± 0.05 | 2.4 ± 0.6 | 0.08 ± 0.00 | 76.6 ± 0.4 |
| Field surprisal (ours) | 0.60 ± 0.01 | 1.1 ± 0.1 | 0.94 ± 0.02 | 0.3 ± 0.0 | 0.08 ± 0.00 | 76.8 ± 1.3 |
| Latent k-NN distance | 0.07 ± 0.01 | 14.5 ± 3.0 | 0.07 ± 0.01 | 18.4 ± 4.1 | 0.08 ± 0.00 | 85.6 ± 1.5 |
| Isolation Forest | 0.24 ± 0.02 | 19.6 ± 2.2 | 0.18 ± 0.02 | 19.8 ± 0.6 | 0.07 ± 0.00 | 85.3 ± 0.9 |
| Fused (mean percentile rank) | 0.46 ± 0.01 | 2.1 ± 0.6 | 0.51 ± 0.08 | 1.5 ± 0.6 | 0.08 ± 0.00 | 79.8 ± 0.7 |
