# AUPRC per experience (mean over seeds; the values of Figure auprc_per_experience)

| Dataset | Method | E2 | E3 | E4 | E5 | E6 | E7 | E8 | E9 | E10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Philadelphia | Ours (gate + feedback + canary) | – | – | – | 0.550 | 0.589 | 0.609 | 0.572 | 0.620 | 0.761 |
| Philadelphia | Ours + EWC (post hoc) | – | – | – | 0.691 | 0.673 | 0.725 | 0.673 | 0.727 | 0.829 |
| Philadelphia | Fine-tuning + replay (v1) | – | – | – | 0.528 | 0.613 | 0.543 | 0.502 | 0.559 | 0.642 |
| Philadelphia | Fine-tuning (SFT) | – | – | – | 0.516 | 0.586 | 0.513 | 0.507 | 0.548 | 0.657 |
| Philadelphia | EWC | – | – | – | 0.532 | 0.658 | 0.659 | 0.624 | 0.731 | 0.781 |
| Philadelphia | EWC + replay | – | – | – | 0.566 | 0.690 | 0.662 | 0.636 | 0.735 | 0.803 |
| Philadelphia | Periodic retraining (every 3 exp.) | – | – | – | 0.649 | 0.723 | 0.776 | 0.744 | 0.793 | 0.859 |
| Philadelphia | Sliding window (last 3 exp.) | – | – | – | 0.593 | 0.706 | 0.647 | 0.546 | 0.633 | 0.714 |
| Philadelphia | SEL (last exp.) | – | – | – | 0.340 | 0.426 | 0.421 | 0.433 | 0.436 | 0.539 |
| Philadelphia | JEL (all exp.) | – | – | – | 0.662 | 0.744 | 0.822 | 0.761 | 0.823 | 0.842 |
| Philadelphia | Isolation Forest | – | – | – | 0.107 | 0.106 | 0.169 | 0.290 | 0.256 | 0.308 |
| Philadelphia | XGBoost (delayed labels) | – | – | – | 0.002 | 0.536 | 0.658 | 0.712 | 0.759 | 0.790 |
| Chicago | Ours (gate + feedback + canary) | – | – | – | 0.885 | 0.768 | 0.751 | 0.718 | 0.783 | 0.828 |
| Chicago | Ours + EWC (post hoc) | – | – | – | 0.855 | 0.878 | 0.903 | 0.883 | 0.924 | 0.907 |
| Chicago | Fine-tuning + replay (v1) | – | – | – | 0.928 | 0.679 | 0.723 | 0.708 | 0.724 | 0.670 |
| Chicago | Fine-tuning (SFT) | – | – | – | 0.914 | 0.742 | 0.728 | 0.723 | 0.760 | 0.655 |
| Chicago | EWC | – | – | – | 0.835 | 0.864 | 0.918 | 0.889 | 0.894 | 0.884 |
| Chicago | EWC + replay | – | – | – | 0.818 | 0.887 | 0.944 | 0.898 | 0.939 | 0.915 |
| Chicago | Periodic retraining (every 3 exp.) | – | – | – | 0.967 | 0.955 | 0.957 | 0.915 | 0.926 | 0.947 |
| Chicago | Sliding window (last 3 exp.) | – | – | – | 0.895 | 0.868 | 0.875 | 0.826 | 0.870 | 0.794 |
| Chicago | SEL (last exp.) | – | – | – | 0.591 | 0.542 | 0.580 | 0.572 | 0.595 | 0.608 |
| Chicago | JEL (all exp.) | – | – | – | 0.956 | 0.960 | 0.920 | 0.926 | 0.938 | 0.941 |
| Chicago | Isolation Forest | – | – | – | 0.125 | 0.163 | 0.169 | 0.216 | 0.228 | 0.284 |
| Chicago | XGBoost (delayed labels) | – | – | – | 0.002 | 0.613 | 0.834 | 0.907 | 0.831 | 0.863 |
| Elliptic | Ours (gate + feedback + canary) | 0.054 | 0.123 | 0.111 | 0.058 | 0.133 | 0.093 | 0.044 | 0.034 | 0.053 |
| Elliptic | Ours + EWC (post hoc) | 0.054 | 0.122 | 0.105 | 0.058 | 0.137 | 0.095 | 0.045 | 0.037 | 0.037 |
| Elliptic | Fine-tuning + replay (v1) | 0.054 | 0.124 | 0.111 | 0.058 | 0.133 | 0.092 | 0.043 | 0.034 | 0.050 |
| Elliptic | Fine-tuning (SFT) | 0.054 | 0.124 | 0.110 | 0.058 | 0.132 | 0.092 | 0.043 | 0.034 | 0.050 |
| Elliptic | EWC | 0.054 | 0.124 | 0.105 | 0.058 | 0.137 | 0.094 | 0.046 | 0.035 | 0.035 |
| Elliptic | EWC + replay | 0.054 | 0.122 | 0.105 | 0.058 | 0.137 | 0.094 | 0.045 | 0.036 | 0.036 |
| Elliptic | Periodic retraining (every 3 exp.) | 0.054 | 0.134 | 0.119 | 0.059 | 0.136 | 0.093 | 0.044 | 0.034 | 0.045 |
| Elliptic | Sliding window (last 3 exp.) | 0.054 | 0.127 | 0.107 | 0.058 | 0.135 | 0.093 | 0.042 | 0.033 | 0.049 |
| Elliptic | SEL (last exp.) | 0.054 | 0.119 | 0.104 | 0.058 | 0.139 | 0.093 | 0.043 | 0.050 | 0.039 |
| Elliptic | JEL (all exp.) | 0.054 | 0.127 | 0.107 | 0.059 | 0.137 | 0.094 | 0.043 | 0.034 | 0.053 |
| Elliptic | Isolation Forest | 0.050 | 0.114 | 0.101 | 0.058 | 0.134 | 0.092 | 0.039 | 0.032 | 0.035 |
| Elliptic | XGBoost (delayed labels) | 0.096 | 0.994 | 0.969 | 0.856 | 0.984 | 0.993 | 0.897 | 0.867 | 0.563 |
