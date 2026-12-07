# Research reports (Week 5 redesign, changelog #61 and #63)

Simulated research agents wrote these reports in two rounds. The master checked each key claim before using it.

**Every number in these reports is exploratory.** The numbers come from seeds 0–4 (Week 4) or 10–17 (clean test). Those seeds had already been seen, so the numbers cannot confirm anything. Confirmatory evidence comes only from the pre-registered tests:

- `docs/design/clean_test_prereg.md`, results in `results/clean_test/`;
- `docs/design/test2_prereg.md`, results in `results/clean_test2/`;
- `docs/design/test3_prereg.md`, results in `results/clean_test3/`.

| File | Topic |
|---|---|
| 00_BRIEF.md | Brief given to round 1. **Error:** it says the seeds change the anomaly draws. In fact seeds 0–4 all used the seed-0 pool (corrected by report 12). |
| 01_director_synthesis.md | Synthesis of round 1; led to option B (clean test, #61) |
| 02–14 | Round 1 topics: continual learning, streaming AD, drift, statistical AD, representation, ensembles, replay, feedback, optimisation, fraud domain, evaluation, literature, engineering |
| 15_review.md | Reviewer: 10 required corrections to the report |
| 16_score_fusion.md | Round 2: conformal p-values, Fisher / min-p fusion |
| 17_continual_math.md | Round 2: why the O1 optimiser failed (rows of unseen values keep their random initial embedding), [UNK] prior, distillation, shrink-and-perturb |
| 18_statistical_scoring.md | Round 2: amount tail, pairwise observed/expected, conformal thresholds. **Caveat:** these scores match how the anomalies are injected |
| 19_tabular_ad_models.md | Round 3, outside the proposal: kNN, ECOD, Isolation Forest, MCM/NPT-AD/ICL; ADBench. None beats our models alone; kNN or Isolation Forest help as a third fusion input, through global anomalies only |
| 20_audit_domain.md | Round 3: Benford, round numbers, duplicates, vendor profiles, ISA 240 rules. No new arm; real-data note on Philadelphia dept 10 (fixed-fee payments, Benford violation) |
| 21_label_efficient.md | Round 3: XGBOD-style fusion with analyst labels (upper bound, learns the injection), learned detector weights (transferable), DevNet, PU learning, query strategies |
| 22_math_statistics.md | Round 3, mathematician: EVT/SPOT alert threshold; why within-batch BH gives no alerts; anytime-valid monitors |
| 23_math_geometry.md | Round 3, mathematician: low-rank, spectral, OT, latent Mahalanobis all fail on local anomalies (outside support, inside convex hull); weight interpolation between models fails |
| 24_math_bayes_optim.md | Round 3, mathematician: mixing predictions of saved versions; EWC λ vs Laplace; why Fisher fusion works and why reweighting adds little |
| 25_test2_followup.md | Master, after test 2: the candidates on the opened seeds 20–27 (script `scripts/explore25.py`, outputs `explore25/`). Isolation Forest as third input and U as fourth input go to test 3; version mixture dropped |

The exploratory scripts of round 2 are in `scripts/`. They were run from a scratch folder, so the paths in them need adjusting. `<scratchpad>` stands for that local scratch folder.
