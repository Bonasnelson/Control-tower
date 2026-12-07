# Training time (min) and canary rollbacks

| Method | Philadelphia train min | Philadelphia rollbacks | Chicago train min | Chicago rollbacks | Elliptic train min | Elliptic rollbacks |
|---|---|---|---|---|---|---|
| Ours (gate + feedback + canary) | 16 ± 1 | 4.2 ± 0.4 | 13 ± 1 | 3.4 ± 1.9 | 20 ± 1 | 0.0 ± 0.0 |
| Ours + EWC (post hoc) | 23 ± 1 | 0.6 ± 1.3 | 19 ± 1 | 0.0 ± 0.0 | 24 ± 5 | 0.0 ± 0.0 |
| Fine-tuning + replay (v1) | 16 ± 0 | 0.0 ± 0.0 | 13 ± 0 | 0.0 ± 0.0 | 20 ± 0 | 0.0 ± 0.0 |
| Fine-tuning (SFT) | 14 ± 0 | 0.0 ± 0.0 | 11 ± 0 | 0.0 ± 0.0 | 19 ± 0 | 0.0 ± 0.0 |
| EWC | 19 ± 0 | 0.0 ± 0.0 | 15 ± 0 | 0.0 ± 0.0 | 24 ± 0 | 0.0 ± 0.0 |
| EWC + replay | 22 ± 1 | 0.0 ± 0.0 | 18 ± 0 | 0.0 ± 0.0 | 26 ± 1 | 0.0 ± 0.0 |
| Periodic retraining (every 3 exp.) | 30 ± 1 | 0.0 ± 0.0 | 24 ± 1 | 0.0 ± 0.0 | 42 ± 0 | 0.0 ± 0.0 |
| Sliding window (last 3 exp.) | 35 ± 0 | 0.0 ± 0.0 | 28 ± 0 | 0.0 ± 0.0 | 50 ± 1 | 0.0 ± 0.0 |
| SEL (last exp.) | 13 ± 1 | 0.0 ± 0.0 | 10 ± 1 | 0.0 ± 0.0 | 18 ± 1 | 0.0 ± 0.0 |
| JEL (all exp.) | 73 ± 0 | 0.0 ± 0.0 | 59 ± 1 | 0.0 ± 0.0 | 103 ± 1 | 0.0 ± 0.0 |
| Isolation Forest | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 |
| XGBoost (delayed labels) | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 | 0 ± 0 | 0.0 ± 0.0 |

Buffer memory (MB) per run: {"chicago/buf1000": 0.0496, "chicago/buf4000": 0.1984, "chicago/buf_diversity": 0.0992, "chicago/buf_filtered": 0.0992, "chicago/buf_high_error": 0.0992, "chicago/ewc1e3": 0.0992, "chicago/ewc1e4": 0.0992, "chicago/ewc1e5": 0.0992, "chicago/ewc_replay": 0.0992, "chicago/fb_budget0005": 0.0992, "chicago/fb_budget002": 0.0992, "chicago/fixed_threshold": 0.0992, "chicago/full": 0.0992, "chicago/full_ewc": 0.0992, "chicago/mask015": 0.0992, "chicago/mask05": 0.0992, "chicago/no_feedback": 0.0992, "chicago/no_gate": 0.0992, "chicago/no_rollback": 0.0992, "chicago/replay": 0.0992, "elliptic/ewc_replay": 1.2589, "elliptic/full": 1.2589, "elliptic/full_ewc": 1.2589, "elliptic/no_gate": 1.2589, "elliptic/replay": 1.2589, "philadelphia/buf1000": 0.0572, "philadelphia/buf4000": 0.2289, "philadelphia/buf_diversity": 0.1144, "philadelphia/buf_filtered": 0.1144, "philadelphia/buf_high_error": 0.1144, "philadelphia/ewc1e3": 0.1144, "philadelphia/ewc1e4": 0.1144, "philadelphia/ewc1e5": 0.1144, "philadelphia/ewc_replay": 0.11440000000000002, "philadelphia/fb_budget0005": 0.1144, "philadelphia/fb_budget002": 0.1144, "philadelphia/fixed_threshold": 0.1144, "philadelphia/full": 0.11440000000000002, "philadelphia/full_ewc": 0.11440000000000002, "philadelphia/mask015": 0.1144, "philadelphia/mask05": 0.1144, "philadelphia/no_feedback": 0.1144, "philadelphia/no_gate": 0.1144, "philadelphia/no_rollback": 0.1144, "philadelphia/replay": 0.11440000000000002}
