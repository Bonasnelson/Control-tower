# Report 25: research candidates checked on the test-2 runs (exploratory)

Written by the master, 2026-12-06, **after** test 2 was opened (changelog #65). Seeds 20–27 are therefore seen; every number below is exploratory and only chooses what test 3 (`docs/design/test3_prereg.md`) tests on fresh seeds 28–35.

Script: `scripts/explore25.py` (in this folder). Outputs: `explore25/<city>_s<seed>.json`. No training: the script re-uses the saved test-2 scores and model versions (`results/clean_test2/`). It rebuilds U's raw scores from the saved versions and recovers U's feedback re-rank factor exactly (largest error 1.5e-7).

## Candidates (from reports 19, 21, 22, 24)
- **IF:** Isolation Forest of the repo (`stream_baselines.iforest_scores`, frequency features, 200 trees, fitted on E1..E_{e-1}) as a third Fisher input (report 19).
- **Um:** version mixture of U over its last 3 accepted versions (report 24).
- **LW / LWF:** detector weights learned by logistic regression from the simulated analyst's verdicts on past alerts (top 1 % of the score in use), over (P, U, IF) / (P, F, IF) (report 21).
- **SPOT:** POT alert threshold at risk q = 5e-3, GPD fitted on the batch above its 95 % quantile (report 22).

## Results (AUPRC E5–E10, mean of 8 seeds; difference vs Fisher(P, F) and seeds better)

| Arm | Phil. AUPRC | vs FPF | Chic. AUPRC | vs FPF | Phil. AP local | Chic. AP local |
|---|---|---|---|---|---|---|
| Fisher(P, F) (confirmed in test 2) | 0.833 | – | 0.770 | – | 0.809 | 0.869 |
| Fisher(P, U) | 0.843 | +0.010 (5/8) | 0.795 | +0.025 (6/8) | 0.835 | 0.877 |
| Fisher(P, IF) | 0.739 | −0.094 (0/8) | 0.794 | +0.024 (7/8) | 0.368 | 0.481 |
| **Fisher(P, F, IF)** | **0.872** | **+0.039 (8/8)** | **0.868** | **+0.098 (8/8)** | 0.670 | 0.790 |
| Fisher(P, U, IF) | 0.879 | +0.045 (8/8) | 0.876 | +0.106 (8/8) | 0.698 | 0.781 |
| **Fisher(P, F, U, IF)** | **0.907** | **+0.074 (8/8)** | **0.877** | **+0.107 (8/8)** | 0.782 | 0.843 |
| Fisher(P, Um, IF) | 0.879 | +0.045 (8/8) | 0.875 | +0.105 (8/8) | 0.696 | 0.783 |
| LW over (P, U, IF) | 0.890 | +0.057 (8/8) | 0.875 | +0.105 (8/8) | 0.742 | 0.786 |
| LWF over (P, F, IF) | 0.884 | +0.050 (8/8) | 0.865 | +0.095 (8/8) | 0.708 | 0.771 |

Alert threshold (mean per experience E5–E10, on Fisher(P, F)): top 1 % gives 70.6 / 64.1 alerts with recall 0.96 / 0.85 and precision 0.29 / 0.29; SPOT q = 5e-3 gives 33.7 / 29.1 alerts with recall 0.89 / 0.79 and precision 0.56 / 0.58. On Fisher(P, F, U, IF), SPOT gives 32.6 / 30.3 alerts, recall 0.94 / 0.88, precision 0.60 / 0.62.

## Reading
1. **IF as a third input is the largest gain** (8/8 seeds in both cities), and it acts through the **global** anomalies (AP global 0.72 → 0.95 Phil., 0.57 → 0.85 Chic.). It costs local AP (0.81 → 0.67, 0.87 → 0.79). Caveat: the injected global anomalies carry never-seen values and amounts 2–5× the 99.9 % quantile, exactly what a frequency-feature forest isolates. IF uses no labels and does not know the recipe, but its gain is on the easiest anomaly type.
2. **Adding U as a fourth input recovers most of the lost local AP** (Phil. 0.67 → 0.78) and gives the best AUPRC. Part of this may be an ensemble effect of two similar continual models (test 2's H6 control showed that a second periodic model adds less than F).
3. **Version mixture is not worth it:** +0.000 to +0.002 inside the fusion (alone: +0.022 / +0.015 on U).
4. **Learned weights add little once IF is in** (LW vs Fisher(P, U, IF): +0.011, 8/8 Phil.; −0.001, 3/8 Chic.) and they need labels. Kept as secondary.
5. **SPOT halves the alert count and doubles precision** at a recall cost of 0.04–0.07. It changes the operating point, not the ranking (AUPRC unchanged).

## Decision for test 3
- Primary: H8 Fisher(P, F, IF) > Fisher(P, F); H9 Fisher(P, F, U, IF) > Fisher(P, F, IF).
- Secondary: LW over (P, F, U, IF), SPOT vs top 1 %, local/global AP, cost.
- Dropped: version mixture.
