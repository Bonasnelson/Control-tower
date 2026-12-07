# W5-11: two proofreading passes (2026-12-07)

**Object:** `report/main.tex` and its figures, tables and bibliography, after the W5-8 layout cut and W5-1.
**Rule:** wording and typography only. No result, claim or number was changed. Every sentence with a number that changed wording is matched again by `scripts/check_report_numbers.py`.

## Pass 1: source read, front to back
Checked: meaning, consistency of terms and symbols, cross-references, reader-facing jargon, spelling (British throughout; "tokenizer" and "$k$-center" are technical names and stay).

| # | Where | Problem | Fix |
|---|---|---|---|
| 1 | Abstract | "AUPRC 0.92 and 0.90" does not say which city is which | "(Philadelphia, Chicago)" added; 297 words |
| 2 | Introduction, closing paragraph | Same for "0.28% and 0.33%" | "on Philadelphia and Chicago" added |
| 3 | Conclusion | Same for "41% and 76% fewer alerts" | "on Philadelphia and Chicago" added |
| 4 | §3.2, after Eq. (2) | "$F$ already counts the categorical fields" reads as a statement about $\Omega$; $G_{e'}$ is used before it is defined | "(not $F$, which counts the categorical fields)"; "admitted records $G_{e'}$ (Eq. (4))" |
| 5 | §3.2 end, §4.4 clean test | "Week 4 system": internal label | "development system" |
| 6 | §4.1 Deviations | Two "therefore" sentences; the "not comparable with the paper" conclusion came after the cap, not after its cause (six columns) | Each conclusion moved next to its cause |
| 7 | §4.3, §4.4 | "Section 4" cited from inside Section 4 for the two development defects | `\label{sec:data}`; both now cite §4.1 |
| 8 | §4.3 Hyper-parameters | "fixed before the final runs", but the `[UNK]` constants were set later (before test 2) | "fixed before the runs that use them" |
| 9 | §4.4 Clean test | "System v2 is 0.28 and 0.23 below periodic retraining" (below in what?) | "System v2's AUPRC is ... below that of periodic retraining". The values are raw differences (`mean_diff`; the 0.05 margin enters only the p-value), checked in `scripts/clean_test_stats.py` |
| 10 | §4.4 Test 3 | "(0.704 against 0.724 here)": which arm is which | "(U 0.704 against F 0.724 in test 3)" |
| 11 | §4.5 Ablations | "In the main runs": no runs are called that | "In the development runs" |

`scripts/check_report_numbers.py` follows items 9 and 10 (wording only).

## Pass 2: compiled PDF
Checked: unresolved references and `??`, overfull boxes, line-break hyphenation, float placement, table contents against the text, the rendered reference list.

| # | Where | Problem | Fix |
|---|---|---|---|
| 12 | Table 4 caption (`make_tables.py`) | "scoring.md.Source:", missing space | Space added in the script and in `tables/ablations.tex` |
| 13 | §4.1 | "OpenDat-aPhilly" broken mid-word | Hyphenation points: Open-Data-Philly |
| 14 | Ref. [27] Weber | "bitcoin" lower-cased by BibTeX | `{Bitcoin}` |
| 15 | Ref. [20] OSFI | "(effective may 1, 2027)" | `{May}` |
| 16 | Refs. [7] Dalle Pezze, [23] Schreyer 2017 | No source printed (abbrvnat ignores `eprint`) | `howpublished = arXiv:2212.11192` / `arXiv:1709.05254` |

Checked with no problem found:
- no `??` and no undefined reference;
- every float is on or next to the page of its first mention (Fig. 1–2 p. 4, Table 1 p. 8, Tables 2–3 p. 10, Table 4 p. 12);
- Tables 2–3 agree with every number quoted in §4.4;
- the other line-break hyphens are ordinary;
- the two underfull-vbox warnings come from float placement and do not show on the page.

## State after both passes
- **Pages:** 14 in total; references from p. 13. 0 overfull boxes.
- **Abstract:** 297 words (limit 300).
- **Numbers:** `check_report_numbers.py` 56/56.
- **Tests:** `pytest` 158 passed.

Partner review of the compiled PDF: **pending** (human step).
