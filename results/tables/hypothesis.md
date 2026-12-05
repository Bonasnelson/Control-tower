# Hypothesis: alert volume at 80% recall, ours vs periodic retraining (paired by seed)

| Dataset | System | Periodic baseline | AV ours (%) | AV baseline (%) | Paired diff. (pp) | Seeds ours lower |
|---|---|---|---|---|---|---|
| Philadelphia | Ours | Periodic retraining (every 3 exp.) | 1.1 | 0.4 | 0.6 ± 0.3 | 0/5 |
| Philadelphia | Ours | Sliding window (last 3 exp.) | 1.1 | 0.7 | 0.4 ± 0.2 | 0/5 |
| Philadelphia | Ours + EWC | Periodic retraining (every 3 exp.) | 0.6 | 0.4 | 0.2 ± 0.2 | 1/5 |
| Philadelphia | Ours + EWC | Sliding window (last 3 exp.) | 0.6 | 0.7 | -0.1 ± 0.2 | 3/5 |
| Chicago | Ours | Periodic retraining (every 3 exp.) | 0.9 | 0.3 | 0.6 ± 0.7 | 0/5 |
| Chicago | Ours | Sliding window (last 3 exp.) | 0.9 | 0.4 | 0.5 ± 0.6 | 0/5 |
| Chicago | Ours + EWC | Periodic retraining (every 3 exp.) | 0.3 | 0.3 | -0.0 ± 0.0 | 2/5 |
| Chicago | Ours + EWC | Sliding window (last 3 exp.) | 0.3 | 0.4 | -0.1 ± 0.1 | 5/5 |
| Elliptic | Ours | Periodic retraining (every 3 exp.) | 76.7 | 75.7 | 1.0 ± 1.1 | 1/5 |
| Elliptic | Ours | Sliding window (last 3 exp.) | 76.7 | 77.4 | -0.7 ± 1.4 | 3/5 |
| Elliptic | Ours + EWC | Periodic retraining (every 3 exp.) | 77.3 | 75.7 | 1.6 ± 1.0 | 0/5 |
| Elliptic | Ours + EWC | Sliding window (last 3 exp.) | 77.3 | 77.4 | -0.1 ± 1.6 | 3/5 |
