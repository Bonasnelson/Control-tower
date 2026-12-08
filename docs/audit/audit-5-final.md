# Audit 5 (final): Week 5 polish and release readiness

**Auditor:** requirements auditor (read-only).
**Performed:** 2026-12-07, on `feature/clean-test` at `98c3800`, plus the uncommitted W5-1 bibliography edits.

**Checks run:**
- the report compiled with tectonic (page count from the log, text from `pdftotext`);
- `scripts/check_report_numbers.py`;
- `pytest`;
- the abstract word count;
- every code manifest of the run queue hashed against the files on disk;
- the fresh-clone test log (#72);
- a read of `docs/plan_changelog.md` #59–#72;
- a read of the three pre-registrations.

## 1. Summary
The report and code are complete and consistent. No check fails.

**The evidence base has changed since audit 4.** Audit 4 found two validity defects in the Week 4 development runs:
- a label-dependent Chicago vocabulary cap;
- one anomaly pool shared by all seeds.

After audit 4, every claim was moved onto three pre-registered tests on fresh seeds, each run under a freeze exception
logged before its runs (#61, #63, #66).

**Results of the three tests:**

| Test | Changelog | Seeds | Result |
|---|---|---|---|
| Clean test | #62 | 10–17 | All 8 hypotheses fail |
| Test 2 | #65 | 20–27 | 7 of 8 supported: Fisher(P, F) beats P, F and a two-model control on both cities; [UNK] helps on Chicago only |
| Test 3 | #68 | 28–35 | H8 supported on both cities; H9 on Philadelphia only |

**The report states every negative result:**
- the clean test failed;
- the system alone does not support the hypothesis;
- H7 fails on Philadelphia, and H9 fails on Chicago;
- the [UNK] gain on Chicago did not replicate;
- on Elliptic, no unsupervised method ranks above chance.

**Release is blocked only by human steps:**
- W5-11 proofreading: done after this audit (addendum, §9);
- the partner reviews are pending (confirmed done by the user, §10);
- the W5-1 bibliography edit is not yet committed.

## 2. Plan vs reality (Week 5 brief)
| Item | Status | Evidence |
|---|---|---|
| Conclusion | Done | §5. Three findings, limits, shadow-mode pilot (#70) |
| Abstract ≤ 300 words, numbers from final tables | Done | 297 words after W5-11 (295 at the audit), counted by script. Its numbers are among the 56 checked |
| References 15–30, ≤ 2 pages, all cited, resolving | Done (W5-1) | 28 entries, 28 `\bibitem`s, all cited. The list takes about 1.6 pages (p. 13 from mid-page, p. 14). The 8 Week 5 entries were checked on 2026-12-06. Hemati 2022 (venue name completed), Schreyer 2022 (NeurIPS 2022 FL workshop added), Dalle Pezze 2022 and OSFI E-23 were re-checked on 2026-12-07. The other entries were not re-fetched, and their metadata are standard (PNAS, NeurIPS, KDD, ICDM, TNNLS, JMLR, CSUR) |
| Layout 12–14 pages, font unchanged | Done | 14 pages including references, 10 pt (#71, #72). Tables moved to `results/tables/`, not deleted. The pre-cut source is kept at `docs/review/report_full_before_w5-8.tex` |
| Every number vs tables | Done | `check_report_numbers.py`: 56/56, also run by `pytest`. It found two wrong numbers, both fixed (#72) |
| Two proofreading passes, logged | Done (addendum §9) | `docs/review/proofreading-w5-11.md` |
| Approach vs code (Eqs., figures, M1–M5) | Done | `docs/review/approach-week5.md`: all match; 4 text fixes, no code change |
| README | Done | Sections: setup, data with snapshot hashes, module options, per-test commands, tables, checks, expected outputs, deviations |
| Fresh-clone test following only the README | Done, with findings | (#72) Install, 151 tests passed + API tests skipped without the dashboard extras, download, quick run, number check. **Findings:** (a) 3 missing dependencies, now added; (b) newer libraries shift the Chicago Isolation Forest input in the 3rd decimal, so `requirements-lock.txt` was added, and with it test 3 reproduces digit for digit; (c) the Chicago portal has grown, so exact Chicago reproduction needs the 22 Nov snapshot |
| Master: plan with dependencies, final checklist | Done | `docs/review/week5_plan.md` |
| Review checkpoints (human) | Done (user, §10) | Partner review after the layout (W5-8) and after W5-11 |
| Release commands | Prepared (W5-13) | `docs/review/release-v1.0.md`. Not to be run before W5-11 and the partner review |

## 3. Results check
- **Statistics:** each test's `stats.json` is produced by its own script from the saved scores. The test tables (`report/tables/tests.tex`, `final_arms.tex`) are generated from those files. Holm families are as pre-registered: 8, 8 and 4 tests.
- **Test 3 numbers:** the auditor re-read `results/clean_test3/stats.md` against the report's §4.4.
  - H8: +0.050 / +0.089, Holm p = 0.016.
  - H9: +0.035 (Philadelphia, supported) and +0.001 (Chicago, CI [−0.008, +0.009], not supported).
  - F4: AUPRC 0.922 / 0.897; AV@80 0.28% / 0.33% against 0.48% / 1.97% for P.
- **Claims are worded at the right strength:**
  - The AV@80 advantage of F4 over P is not a pre-registered hypothesis. The report labels it "descriptive" and attributes it to the combination, not to our system alone.
  - The Isolation Forest gain is attributed to the injection procedure (§4.4, §4.6).
  - The test-3 candidates were chosen on the opened test-2 seeds. This is stated in §4.3 and §4.6.
- **Development runs (seeds 0–4):** these are reported without significance claims. The Chicago optimism from the label-dependent cap is quantified in the text: periodic retraining 0.94 in development against 0.68–0.69 in the tests.

## 4. Reproducibility and freeze
- **Freeze:** every run after the Dec 5 freeze belongs to a group opened by a user exception logged before its runs:
  - C1 (#59);
  - T, the clean test (#61);
  - TU and T2 (#63);
  - T3 (#66).

  No run outside these groups was found. `results/logs/pipeline_runs.md` lists 281 runs started after the freeze,
  exactly the groups' 15 + 144 + 10 + 64 + 48 jobs, and `queue.log` shows five queue starts matching them.
- **Code manifests vs today's files:**

  | Manifest | Runs | Files changed since | Assessment |
  |---|---|---|---|
  | `20261206_185735` | T3 | `scripts/make_tables.py` only (a caption string) | Run code unchanged |
  | `20261206_123855` | T2 | `src/controltower/fusion.py` (functions added for test 3: `LearnedWeights`, `spot_threshold`), `make_tables.py`, `run_queue.py` (T3 jobs) | `fisher` and `rank_pvalues` unchanged in content; `test3_stats.py` reproduces the test-2 numbers |
  | `20261205_145753` | Clean test | `masked.py`, `loop.py`, `run_pipeline.py`, `train.yaml` (the [UNK] prior and `model_seed_offset`, both behind flags defaulting to off, #63) | Defaults reproduce the old path (unit tests); old runs were not re-run |

  The Week 4 manifests show later flag-guarded changes (#61, #63). Their results stay reproducible only through those defaults; this is tested, not re-run.
- **Fresh clone:** with `requirements-lock.txt` and the 22 Nov Chicago snapshot, `test3_stats.py` reproduces `results/clean_test3/stats.md` exactly. Without the snapshot, the script stops on its stream check rather than printing wrong numbers. **Risk:** the Chicago snapshot is not in the repository; see §7.
- **Tests:** `pytest` passes 158 tests (152 without the dashboard extras).

## 5. Changes since the last audit (#59–#72)
| Rows | Change | Assessment |
|---|---|---|
| #59–#60 | Post-hoc Ours + EWC (C1) | Accepted in audit 4's addendum |
| #61–#62 | Clean test: leak fix, fresh pools, O1 and v2 tested; all fail | Clean pre-registration; negative result reported |
| #63–#65 | Research round 2; [UNK] constants on seed 0; test 2 | Pre-registered before its runs |
| #66–#68 | Exploratory check on the test-2 seeds; test 3 | Pre-registered before its runs. Exploratory status disclosed. H9 failure on Chicago reported |
| #67, #69–#71 | Week 5 report work: references, Results rewrite, Abstract/Intro/Conclusion, layout cut | No result removed; moved tables are in `results/tables/` |
| #72 | Approach-vs-code, number check, README, fresh-clone test | Two number errors fixed; dependency gaps fixed |

**Weakening rows are marked:** #62, #65 and #68 are marked "Yes" in the Weakens column, and the report reflects each.

## 6. Requirements table
| Req. | Status | Evidence | Open |
|---|---|---|---|
| R1 Novelty | PASS | Contribution stated as the combination: a governed continual system, a label-free Fisher fusion with retraining, and a pre-registered evaluation. Related Work positions it (MCM, AVF, Das & Schneider, GDumb). The original hypothesis is reported as not supported for the system alone | – |
| R2 Approach | PASS | All equations match the code (`approach-week5.md`). Figures 1–2 match. M3's inactive exclusion path is stated in the Introduction | Partner review |
| R3 Ablations | PASS | Ablations 1–8 (Table 4, ablation 2 in `results/tables/scoring.md`), plus the tests' controls (H6 two-model control, H7/H9) | – |
| R4 Datasets | PASS | Three datasets. The tests use the two cities; Elliptic appears in the development runs only, and the report says the tests are on the cities. The final detector was not run on Elliptic, which is stated implicitly ("on the cities"). Synthetic-anomaly limits are in §4.6 and the Conclusion | – |
| R5 Placement | PASS | Datasets only in §4.1, results only in §4 and the Introduction/Abstract summaries | – |
| Pages | PASS | 14 including references | – |
| References | PASS | 28 (15–30), about 1.6 pages, all cited | Commit the W5-1 edit |
| Abstract | PASS | 297 words | – |
| Numbers | PASS | 56/56 by script | – |
| Fresh clone | PASS with risk | Works following the README; exact Chicago reproduction needs the 22 Nov snapshot | §7 |
| Proofreading | PASS | Two logged passes (§9) | – |
| Freeze | PASS | All post-freeze runs under logged user exceptions | – |

**Verdict:** no FAIL. **Ready for release** (proofreading logged, §9; partner review confirmed, §10).

## 7. Risks
- **The Chicago data snapshot (medium).** The portal changed after our download. Options for the user:
  - (a) keep the snapshot privately and give it on request, as the README says now;
  - (b) add the 20 MB raw CSV to the repository or a release asset; Chicago's open-data terms allow redistribution, but the user should confirm this;
  - (c) accept that Chicago numbers can only be reproduced approximately.
- **Final detector not shown on Elliptic.** This is acceptable because the report states that the tests use the cities. A reader may still ask; the Conclusion's limits cover it.
- **Development results are kept** with their defects disclosed. A reader could still quote them; the text labels them development results each time.
- **Pages at the limit.** Any proofreading addition must be offset by a cut.

## 8. Required actions (through the master)
- **User:**
  - commit the W5-1 bibliography edit and this audit;
  - partner review of the compiled report;
  - decide on the Chicago snapshot (§7);
  - then two proofreading passes (W5-11) or ask the master to run them.
- **Master:** log the two proofreading passes in `docs/review/` and re-run `check_report_numbers.py` and the page count after them.
- **Release (W5-13):** only after the above. The commands are in `docs/review/release-v1.0.md`.

## 9. Addendum (2026-12-07, after W5-11)
The auditor re-checked after the two proofreading passes (`docs/review/proofreading-w5-11.md`, 16 fixes).
- **Results unchanged:** wording and typography only. No result or claim changed.
- **Numbers:** 56/56. The two reworded sentences with numbers are matched again by the checker.
- **Report:** 14 pages, references from p. 13; 0 overfull boxes, no undefined reference.
- **Abstract:** 297 words.
- **Tests:** `pytest` 158 passed.
- **References:** two arXiv entries now print their source; two capitalisations fixed.

The remaining blocker is the partner review (human). The Chicago snapshot decision (§7) is open, but it does not block the release.

## 10. Addendum (2026-12-07, release)
- **Partner review:** confirmed done by the user.
- **Chicago snapshot (§7):** option (a) chosen by the user. The file stays private and is given on request, as the README says.
- **Release:** `main` and tag `v1.0.1` both point at `a0651b7`, the merge of `feature/clean-test` at `903ab2b` into the initial LICENSE commit. On it, `pytest` passes 158 tests and `check_report_numbers.py` 56/56.
- **Older tag:** `v1.0` was pushed earlier on `98c3800`, before W5-1 and W5-11, and is kept unchanged.

**Final verdict:** PASS, released.

## 11. Addendum (2026-12-07, after test 4, review and humanizing)
Re-checked on `feature/clean-test` at `f0ee6a9` (5 commits after the last push), plus the README update for test 4.

- **Freeze:** two exceptions since §10, both logged before their runs: the test-4 pilot (#77, tag
  `test4-pilot-prereg`, design data only) and the small test 4 (#79, tag `test4-prereg` on `f27fb56` at 12:38:49;
  first run 12:39:18). The deviation from the pilot's 24 seeds per city to 4 (cities pooled) is disclosed in the
  pre-registration, the setup section and Threats.
- **Test-4 code:** the manifest `results/final/code_manifest_20261207_123918.json` records commit `f27fb56` (= the
  tag) with a clean tree. Of its 56 hashed files, only `check_report_numbers.py`, `make_tables.py` and
  `make_test_tables.py` differ now; they print tables and check text, and no run uses them.
- **Results:** `results/clean_test4/stats.json`: H10 ratio 0.269 [0.161, 0.444], H11 0.768 [0.660, 0.880], 8/8
  units each, p_Holm 0.0078; both supported. The report, Table 1 and the README give these numbers.
- **Review and humanizing:** two review rounds (items 1-40, `docs/review/review-log-report.md`); humanizing in
  cleanup mode (`docs/review/humanizing-log.md`) changed no number, citation key, label or equation (compare script).
- **Numbers:** 61/61.
- **Report:** 14 pages, references from p. 13 to p. 14; 0 overfull boxes.
- **Abstract:** 292 words (PDF, Word-style count).
- **Tests:** `pytest` 158 passed, 2 warnings in 80.95s (0:01:20).
- **README:** now lists the PU and T4 queue groups, `test4_stats.py`, the test-4 compute time and the H10/H11
  results.

Open, not blocking: the title (user decision; the peer notes "Explainable" claims more than the tests show) and
exception requests 28-29 (not run).

**Verdict:** PASS, ready for release v1.1 once the user commits this addendum and the README.
