# Main comparison: AUPRC and alert volume at 80% recall (%)

| Method | Philadelphia AUPRC | Philadelphia AV@80% | Chicago AUPRC | Chicago AV@80% | Elliptic AUPRC | Elliptic AV@80% |
|---|---|---|---|---|---|---|
| Ours (gate + feedback + canary) | 0.62 ± 0.04 | 1.1 ± 0.3 | 0.79 ± 0.06 | 0.9 ± 0.7 | 0.08 ± 0.00 | 76.7 ± 0.9 |
| Ours + EWC (post hoc) | 0.72 ± 0.03 | 0.6 ± 0.2 | 0.89 ± 0.03 | 0.3 ± 0.0 | 0.08 ± 0.00 | 77.3 ± 0.6 |
| Fine-tuning + replay (v1) | 0.56 ± 0.03 | 1.4 ± 0.3 | 0.74 ± 0.02 | 0.9 ± 0.2 | 0.08 ± 0.00 | 77.7 ± 1.5 |
| Fine-tuning (SFT) | 0.55 ± 0.02 | 1.4 ± 0.2 | 0.75 ± 0.02 | 0.9 ± 0.2 | 0.08 ± 0.00 | 77.8 ± 0.7 |
| EWC | 0.66 ± 0.04 | 0.7 ± 0.1 | 0.88 ± 0.02 | 0.3 ± 0.0 | 0.08 ± 0.00 | 78.2 ± 0.7 |
| EWC + replay | 0.68 ± 0.05 | 0.6 ± 0.1 | 0.90 ± 0.03 | 0.3 ± 0.0 | 0.08 ± 0.00 | 78.0 ± 0.8 |
| Periodic retraining (every 3 exp.) | 0.76 ± 0.03 | 0.4 ± 0.0 | 0.94 ± 0.02 | 0.3 ± 0.0 | 0.08 ± 0.00 | 75.7 ± 1.0 |
| Sliding window (last 3 exp.) | 0.64 ± 0.02 | 0.7 ± 0.1 | 0.85 ± 0.03 | 0.4 ± 0.1 | 0.08 ± 0.00 | 77.4 ± 1.4 |
| SEL (last exp.) | 0.43 ± 0.01 | 2.1 ± 0.2 | 0.58 ± 0.04 | 1.0 ± 0.1 | 0.08 ± 0.00 | 83.0 ± 1.3 |
| JEL (all exp.) | 0.78 ± 0.03 | 0.4 ± 0.0 | 0.94 ± 0.01 | 0.3 ± 0.0 | 0.08 ± 0.00 | 74.5 ± 1.6 |
| Isolation Forest | 0.21 ± 0.05 | 17.6 ± 3.1 | 0.20 ± 0.02 | 19.6 ± 0.8 | 0.07 ± 0.00 | 85.3 ± 0.8 |
| XGBoost (delayed labels) | 0.58 ± 0.02 | 24.6 ± 3.7 | 0.67 ± 0.01 | 19.1 ± 2.0 | 0.80 ± 0.00 | 17.1 ± 0.3 |
| Random ranking (chance level) | 0.003 | 80.0 | 0.003 | 80.0 | 0.128 | 80.0 |

Seeds per row: Ours (gate + feedback + canary): 0,1,2,3,4; Ours + EWC (post hoc): 0,1,2,3,4; Fine-tuning + replay (v1): 0,1,2,3,4; Fine-tuning (SFT): 0,1,2,3,4; EWC: 0,1,2,3,4; EWC + replay: 0,1,2,3,4; Periodic retraining (every 3 exp.): 0,1,2,3,4; Sliding window (last 3 exp.): 0,1,2,3,4; SEL (last exp.): 0,1,2,3,4; JEL (all exp.): 0,1,2,3,4; Isolation Forest: 0,1,2,3,4; XGBoost (delayed labels): 0,1,2,3,4
