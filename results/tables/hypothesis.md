# Hypothesis: alert volume at 80% recall, ours vs periodic retraining (paired by seed)

| Dataset | Periodic baseline | AV ours (%) | AV baseline (%) | Paired diff. (pp) | Seeds ours lower |
|---|---|---|---|---|---|
| Philadelphia | Periodic retraining (every 3 exp.) | 1.1 | 0.4 | 0.6 ± 0.3 | 0/5 |
| Philadelphia | Sliding window (last 3 exp.) | 1.1 | 0.7 | 0.4 ± 0.2 | 0/5 |
| Chicago | Periodic retraining (every 3 exp.) | 0.9 | 0.3 | 0.6 ± 0.7 | 0/5 |
| Chicago | Sliding window (last 3 exp.) | 0.9 | 0.4 | 0.5 ± 0.6 | 0/5 |
| Elliptic | Periodic retraining (every 3 exp.) | 76.7 | 75.7 | 1.0 ± 1.1 | 1/5 |
| Elliptic | Sliding window (last 3 exp.) | 76.7 | 77.4 | -0.7 ± 1.4 | 3/5 |
