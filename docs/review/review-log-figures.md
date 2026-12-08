# Review log: figures and report review (2026-12-07)

Brief: figures in the style of the original paper (own drawings, from our code and saved results), then seven read-only
reviewers (academic, scientific, editor, figures, math/notation, skeptical peer, proofreader). The master merged the
reviews, removed duplicates and assigned fixes: **F** = figure agent, **R** = report agent, **C** = code agent.
Reviewers never edited files and no new experiment was run (test 4 was already running under its own freeze
exception, #79).

## Figures built (figure agent)
| Figure | Source | Notes |
|---|---|---|
| 1 Pipeline (`figures/pipeline.tex`) | TikZ, matches `run_seed` | Recoloured by role, Font Awesome icons, drawn at true size (7-8 pt) after round 1 |
| 2 Architecture (`figures/architecture.tex`) | TikZ, matches `masked.py` | Recoloured, encoder/decoder bands, free-floating note removed |
| 3 Stream (`figures/stream.pdf`) | `scripts/make_figures.py` from the rebuilt test-3 stream and `results/final/elliptic_full_s0.csv` | Replaces Table `stream` |
| 4 Test 3 arms (`figures/test3_arms.pdf`) | `make_figures.py` from `results/clean_test3/stats.json` | Replaces Table `final_arms`; seeds as dots, mean ± std |
| 5 Fusion example + alert card (`figures/fusion_example.tex`) | `make_figures.py` from the saved test-3 scores and audit log | Two real injected anomalies; selection disclosed in the caption |
Style: `scripts/fig_style.py` (Okabe-Ito, one colour + marker per method, Times-like 8-9 pt). Palette checked with
the dataviz validator (CVD worst ΔE 11.4; sky blue and orange below 3:1 contrast, so every arm is labelled directly).
Tools: scientific-visualization skill (K-Dense, MIT) installed; scientific-schematics rejected (sends content to an
external AI service and draws unverifiable parts); SciencePlots, Graphviz, draw.io and Inkscape not needed.

## Round 1
| # | Reviewer | Issue | Sev. | Fix | Owner | Status |
|---|---|---|---|---|---|---|
| 1 | Scientific | F4 "highest AUPRC / lowest AV on both cities" is false on Chicago (F3 AV 0.322 < 0.329; LW4 AUPRC 0.902) | high | Caption and text: "highest of the equal-weight arms"; ties with F3 on Chicago | R | fixed |
| 2 | Scientific, peer, academic | AV@80 results presented as tested; F4 chosen on the same seeds | high | "(descriptive)" in abstract, intro, conclusion; "after this analysis we took F4"; confirmatory AV test = test 4 (H10) | R | fixed (test 4 pending) |
| 3 | Math, scientific, peer | "41% and 76% fewer" not reproducible from the printed means | high | "(mean of the per-seed reductions)" | R | fixed |
| 4 | Figures | Pipeline text 3-5 pt after \resizebox | high | Redrawn at true size, \scriptsize bodies | F | fixed |
| 5 | Peer | Title and framing promise more than the confirmed result | high | Title is the user's decision (changed in v1.1) | user | open |
| 6 | Editor | Intro repeats the abstract; Fig. pipeline caption repeats the Overview; Benford paragraph unused; [UNK] constants stated 3 times; M3 result in a contribution bullet | high/med | Paragraphs shortened or removed (about 20 lines) | R | fixed |
| 7 | Editor, figures | Table 2 repeats the reference row 7 times; Table 1 repeats the test name per row | high/low | Generator changes; space no longer needed | C | deferred (round 2 / test-4 integration) |
| 8 | Academic | JEL has the lowest ΔFP on both cities, not only Philadelphia | med | Verified in the paper (Chicago JEL −0.96 vs ER −0.50); sentence corrected | R | fixed |
| 9 | Academic | Outlier-ensemble literature missing | med | Kriegel et al. 2011 and Aggarwal & Sathe 2017 added (Crossref-verified); 30 references | R | fixed |
| 10 | Academic | "M2: Privacy-aware memory" claims a property never built | med | Renamed "M2: Replay memory" | R | fixed |
| 11 | Academic | Rank p-values called "conformal-style" | low | "in the spirit of conformal p-values, without a held-out calibration set" | R | fixed |
| 12 | Scientific | Canary rollback needs five lost records, not four | med | Corrected | R | fixed |
| 13 | Scientific, math | θ* after a rollback ambiguous | med | Defined as the post-training parameters, kept after a rollback | R | fixed |
| 14 | Scientific | Fusion example records selected but not disclosed | med | Caption says how A and B were chosen | F | fixed |
| 15 | Scientific | "label-free combination" overstated | med | "a rule that uses no labels; the continual inputs learn from verdicts" | R | fixed |
| 16 | Scientific | Ablations cover the development system only | med | Scope stated in 4.5 and the conclusion; ablating F/F4 would need a new experiment (user exception) | R | fixed (text) |
| 17 | Math | α (gate) vs α (Holm); p_e vs p_k; C_e vs C; n reused; b_e note misplaced; ℝ^d with d unset | med/low | α_g, π_e, S_e, \|E_e\|, d = 16, sentence moved | R | fixed |
| 18 | Math | F = field count and arm F | med | Disclosed in the text; renaming every occurrence is risky this late | R | won't fix |
| 19 | Proofreader | H2 "0.28 and 0.23 below" might include the margin | med | Checked: mean_diff is the raw gap (0.458 − 0.740 = −0.282) | – | rejected (correct as is) |
| 20 | Proofreader | Fig. 5 not cited in text; figure order; eqref in figure; "threshold threshold"; separators | med/low | Fixed | R/F | fixed |
| 21 | Figures | Stream legend crowding, near-identical greys, hairline illicit; Fig. 4 labels; Fig. 5 arrow from wrong row | med/low | Fixed | F | fixed |
| 22 | Scientific | Bootstrap CI narrow with 8 seeds; Ω wording; budget 0.5% on Chicago; LW4 "no better"; seed sizes | low | Fixed | R/C | fixed |
| 23 | Academic | One more non-image continual-AD reference | low | Reference cap (30) reached | – | won't fix |

Page count after round 1: 14 (references from p. 13, about 1.2 pages); number check 56/56; no overfull boxes.

## Round 2
Same seven reviewers on the round-1 version. Peer score 7.5 → 8.0/10. No new high-severity issue.

| # | Reviewer | Issue | Sev. | Fix | Owner | Status |
|---|---|---|---|---|---|---|
| 24 | Scientific | Canary sentence garbled by the round-1 edit ("four ... four detected records") | med | Repaired | R | fixed |
| 25 | Peer | "Labels never train the model" is false (verdicts feed feedback and regime confirmation) | med | "Labels reach the model only through the simulated analyst's verdicts on alerts (about 1% of the records) and its regime confirmations" | R | fixed |
| 26 | Editor | [UNK] constants not pointed to; Elliptic result missing from the intro; provenance sentence in Results | med/low | Pointer to Section 4.1; Elliptic sentence added; provenance sentence removed | R | fixed |
| 27 | Academic | Conclusion "every claim"; abstract AUPRC not marked descriptive | low | "every comparative claim"; "(Philadelphia, Chicago; descriptive)" | R | fixed |
| 28 | Math | 41%/76% qualifier missing in the conclusion; ΔFP undefined; U pointed to the wrong section | med/low | "(descriptive: mean per-seed reduction ...)"; "loss gap ΔFP"; `\label{sec:unk}` | R | fixed |
| 29 | Proofreader | Conclusion "the gate's exclusion path is almost unused" no longer supported by the text | med | Clause removed | R | fixed |
| 30 | Proofreader | "continual model F" unclear; "computed from the saved scores" (when?); Fisher(P, F, IF) breaks across lines; "20--27" breaks | low | "arm F in Section 4"; "computed at the end"; non-breaking spaces and \mbox | R | fixed |
| 31 | Figures, proofreader | Fig. 4: F4 values 0.28/0.33 ambiguous above the marker; axis label "AV@80" | med/low | Values right of each error bar; "AV@80%: % of records alerted" | F | fixed |
| 32 | Figures, proofreader | Fig. 3 Elliptic: licit grey too light, y ticks only 0/20, shutdown label crowds the title | low | Mid grey, ticks 0/10/20/30, label moved into the free space | F | fixed |
| 33 | Proofreader | Fig. 1: "(3)" wraps inside the M1/M2 box | low | Own line | F | fixed |
| 34 | Editor, peer | Table 2 repeats the reference row in every block (space needed for test 4) | med | Generator prints the reference once (6 rows fewer); caption updated | C | fixed |
| 35 | Figures | Fig. 2 still scaled by \resizebox (text about 6.7 pt); encoder label "MLP 256→128" | low | Kept: redrawing at true size would not fit 5.5 in; label matches `masked.py` | – | won't fix |
| 36 | Figures | White space on page 8 | low | Float placement; revisited after test 4 is added | R | deferred |
| 37 | Peer | Title and opening promise more than the confirmed result | high (r1) | User decision | user | open |
| 38 | Math | F = field count and arm F | low | As round 1 (#18) | – | won't fix |

Page count after round 2: 14 (references from p. 13; last page text ends at 9.25 in); number check 56/56; no overfull
boxes; pytest 158 passed. Round 3 not needed for the figures (no high-severity issue left apart from the user's title decision);
a check of the test-4 text is planned when test 4 finishes.
