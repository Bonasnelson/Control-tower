# Week 5 plan (final polish), started 2026-12-06

No fixed deadline (user, 2026-12-06). Freeze: in force, apart from the user's exceptions #61, #63 and #66 (test 3, running). Git: the user commits; one commit per task (files and commands are given at the end of each task).

## Final system (what the report presents)
The pre-registered tests replace the Week 4 development runs as the evidence:
- **Clean test** (#62, seeds 10–17): all 8 hypotheses fail; the O1 optimiser fix lowers AUPRC; it is explained (rows of unseen values keep their random norm).
- **Test 2** (#65, seeds 20–27): Fisher(P, F) beats P, F and the two-model control on both cities (8/8 seeds each). [UNK] helps on Chicago only.
- **Test 3** (#66, #68, seeds 28–35): H8 Fisher(P, F, IF) > Fisher(P, F) supported on both cities (8/8); H9 Fisher(P, F, U, IF) > Fisher(P, F, IF) supported on Philadelphia only (Chicago +0.001).

The proposed detector is **F4 = Fisher(P, F, U, IF)** (#68): highest AUPRC on both cities, confirmed over F3 on Philadelphia only. The Week 4 numbers (seeds 0–4) stay in the report as development results, with their two validity defects disclosed.

## Tasks and dependencies

| # | Task | Owner | Depends on | Status |
|---|---|---|---|---|
| W5-1 | References: 8 verified entries (Fisher, Holm, Bates, Siffer, MCM, GDumb, AVF, Das & Schneider), each cited | report | – | done (28 entries, re-checked 2026-12-07) |
| W5-2 | `scripts/make_test_tables.py`: LaTeX tables of the three pre-registered tests from `results/clean_test*/stats.json` | code | test 3 done | done (tables generated) |
| W5-3 | Approach: rank p-values and Fisher fusion, [UNK] prior, IF input; Figure 2 caption; Eqs. vs code check | report + code | test 3 outcome for the IF text | done (#72) |
| W5-4 | Experiments: protocol (development vs confirmatory seeds, sign-flip + Holm), results of the three tests, global/local AP split, cost under both accountings | report | W5-2 | done (#69) |
| W5-5 | Reviewer corrections 1–10 (`docs/research/15_review.md` §5.1) and the Philadelphia dept-10 / Benford note (§4.1) | report | – | done (in #69–#72; corrections 7–9 minus three minor sub-points, left out at the page limit) |
| W5-6 | Threats to validity (synthetic drift, injection-matched detectors, shared pool in seeds 0–4, transductive vocabulary, Elliptic) | report | – | done (§4.6 Threats to validity, #69, #71) |
| W5-7 | Introduction rewritten around the confirmed result; Abstract (≤ 300 words, counted); Conclusion | report | W5-4 | done (#70) |
| W5-8 | Layout to 12–14 pages (font unchanged; cut text, move the earlier single-experience ablations out) | report | W5-7 | done (#71) |
| W5-9 | Every number in the text checked against the tables (script) | master | W5-8 | done (#72) |
| W5-10 | README (setup, data, per-module and per-test commands, tables, tests, expected outputs); fresh-clone test | code | W5-2 | done (#72); Chicago data snapshot needed for exact reproduction |
| W5-11 | Two proofreading passes, logged | master | W5-9 | done (`docs/review/proofreading-w5-11.md`, 16 fixes) |
| W5-12 | `docs/audit/audit-5-final.md` | auditor | all | done (no FAIL; ready after the partner review, addendum §10) |
| W5-13 | Release commands (merge, tag v1.0) for the user, after W5-10 and W5-11 | master | all | done: `main` and tag `v1.0.1` = `a0651b7` (#75) |

Review checkpoints (human): partner review of the compiled report after W5-8 and after W5-11. **Confirmed done** by the user on 2026-12-07.

**Week 5 is complete** (#75). The Chicago snapshot stays private and is given on request (user, 2026-12-07).
