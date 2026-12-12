# Review log: full report review (brief "Report review and humanizing", 2026-12-07)

Seven read-only reviewers (academic, scientific, editor, figures, math/notation, skeptical peer, proofreader) read the
whole report after test 4 was added (14 pages). Reviewers edited no file and ran no experiment. The master checked
every factual claim of a review against the result files or the repository before acting on it, merged duplicates and
assigned fixes: **R** = report text, **F** = figures, **C** = code (generators, number check), **U** = user decision.
The earlier figure review is in `review-log-figures.md` (items 1-38).

## Round 1

Checks by the master before fixing: F4/C3 ratio on test 4 recomputed from `results/clean_test4/stats.json` (0.873,
0.907, pooled 0.889, 8/8); tag `test4-prereg` on f27fb56 at 12:38:49, first T4 run started 12:39:18; gate decisions of
the 16 test-4 F/U runs: 84 stable, 58 regime change, 2 anomaly (plus 16 first); Hemati et al.'s framing of JEL as the
reference confirmed in `docs/research/02_continual_learning.md`; Schreyer et al. 2022's per-client drift detection
confirmed in `docs/literature/novelty_check.md`.

| # | Reviewer(s) | Issue | Sev. | Fix | Owner | Status |
|---|---|---|---|---|---|---|
| 1 | Peer, scientific, editor | Abstract, intro and conclusion led with test-3 numbers, the seeds that selected F4 | high | Headlines now use test 4: ratios 0.27 (vs P) and 0.77 (vs C4), per-city AV 0.27%/0.37% vs 0.50%/3.05%, "4 per city, cities pooled"; test-3 numbers kept in Results, marked "descriptive, tested in test 4" | R, C | fixed |
| 2 | Editor | Abstract over 300 words (Word-style count 307) | high | Trimmed to 295 (count from the PDF, line-break hyphens joined) without dropping a claim | R | fixed |
| 3 | Proofreader | Results opening said Figure 4 shows "the last" test (now test 4) | high | "Figure 4 shows the arms of test 3" | R | fixed |
| 4 | Math, figures, editor, proofreader | P', P_U, C4, F4 used before definition (Table 1, Figs 4-5) | high | P' defined in test 2; C4 and P_U defined before use in test 4; F4/C4 in the Table 1 caption; F4 in the Fig 4 caption | R, C | fixed |
| 5 | Academic | "report that CL beats retraining on all data" contradicts JEL being retraining on all data | high | "with JEL as the reference: in their tables it has the lowest loss gap on both cities" | R | fixed |
| 6 | Peer, scientific | Label-access asymmetry: F and U use analyst verdicts and an injected-type canary, P/C4 do not; H11 credits more than continual learning | high/med | Stated in Results "Test 4" and in the Conclusion ("credits the continual system with its feedback, not continual learning alone") | R | fixed |
| 7 | Peer | Title and "explainable" promise more than the confirmed result; reason codes come from F only | high | Reason-code scope stated in Sec. 3.7; title changed to "Combining Continual and Retrained Detectors ..." (user, changelog #88) | R, U | fixed |
| 8 | Scientific | C4 weak on Chicago; F4 vs the stronger retrained-only Fisher(P,P',IF) not reported | med | "Against Fisher(P, P', IF) ... F4's ratios are 0.87 and 0.91 (descriptive)" (checked by `check_report_numbers.py`) | R, C | fixed |
| 9 | Scientific, proofreader, editor | Test-4 pre-registration described as committed after its runs; 24-seed shortfall not in Threats | med/low | "the first three were committed only after their runs, test 4's before its first run (tag test4-prereg)"; Threats: "4 of the 24 seeds per city its pilot asked for" | R | fixed |
| 10 | Scientific | Drift gate barely exercised in test 4 | low | Threats: "labelled only 2 of the 144 updates of F and U as anomalies" | R | fixed |
| 11 | Editor, proofreader, math | Setup paragraph: double "and", "test 1" never named, test-4 sentence unclear and misplaced | med | Rewritten: clean test (test 1), test-4 statistic (log AV@80% ratio, log 0.8 / 0), pilot and deviation in one place | R | fixed |
| 12 | Editor, academic | "Every claim ... rests on the tests" too broad | med | "Every claim that one method beats another ...; all other numbers are descriptive" (abstract, intro, results) | R | fixed |
| 13 | Academic | Hemati cited for "more and more false alerts"; Schreyer 2022 over-generalised; Dal Pozzolo precedent for joining models of different recency; contribution bullet "label-free combination rule" reads as new method; E-23 inference | med/low | Citations and wording corrected; Dal Pozzolo sentence added; bullet renamed "Joining continual and retrained detectors"; "ordered loosely along the E-23 lifecycle" | R | fixed |
| 14 | Academic | Fisher statistic has no calibrated null with dependent detectors | low | Clause added in Sec. 3.7 | R | fixed |
| 15 | Math | Symbol clashes P_e (pool) vs arm P, R_e vs R_c, e_j vs experience e; Eqs. (mmd), (canary-recall) never referenced; n_x, n_y undefined | med/low | Pool removed from M2 text, reference set \mathcal{R}_e, one-field mask \mathbf{1}_j; both equations referenced; n_x, n_y defined | R | fixed |
| 16 | Math | Remaining letter reuse (b, k, n, t, p; F field count vs arm F) | low | Standard and clear from context; renaming everything is risky this late | – | won't fix |
| 17 | Math, figures | Fig 1 used unindexed sets; Fig 2 "share of tokens" and [MASK]_j vs text "probability ρ", u_j | low | Fig 1: G_e ∪ M_{e-1} ∪ N_e; Fig 2 and caption: "each token w.p. ρ", u_j | F | fixed |
| 18 | Figures | Fig 1 analyst arrow ran through "normals N" | med | Rerouted below the memory box | F | fixed |
| 19 | Figures | Fig 4 caption "every arm" (LW4 not drawn) | med | "every equal-weight arm" | R | fixed |
| 20 | Figures | Fig 5 arrow seemed to point from B; empty p cells for F4 | low | Arrow labelled "A"; "--" in F4's p cells | F | fixed |
| 21 | Figures | Fig 3 "20" labels tiny and crowding titles | low | Removed (caption states 20 per experience) | F | fixed |
| 22 | Figures, proofreader | Table 1: "Units" undefined, "seed-bootstrap" wrong for test 4, line breaks, scaled below natural size | med/low | Caption defines Units and F4/C4, "bootstrap interval over units", unit~= ties; shorter labels ("Test 1", "Supp.") | C | fixed (scaling: partly) |
| 23 | Figures | Fig 4 plots arithmetic means on a log axis; test 4 uses geometric means | low | Text and caption state arithmetic mean ± std for test 3; test 4 states geometric means | – | won't fix |
| 24 | Proofreader | "first test rejected both planned improvements"; "its training cost" ambiguous; "~$<$" breaks | low | "supported neither planned improvement"; "the training cost of periodic retraining"; non-breaking spaces | R | fixed |
| 25 | Proofreader | Chicago SPOT recall 0.895 printed 0.89 | low | Printed by the number check's own formatting of the stored float (0.8949...); consistent with the source | – | rejected (correct) |
| 26 | Scientific | Development text "0.68-0.69 in the tests" outdated by test 4 | low | "0.64-0.69"; number check now includes test 4 | R, C | fixed |
| 27 | Academic | One feedback-driven anomaly-detection reference missing (e.g. Das et al. 2016) | med | Bibliography at the 30-entry cap and the metadata unverified; not added | – | won't fix |
| 28 | Peer | Exception request: F4 with gate, feedback and canary off in F (seeds 36-39) | – | Not run (freeze); sent to the user | U | open |
| 29 | Scientific | Exception request: extend test 4 to 24 seeds per city | – | Not run (freeze); sent to the user | U | open |

Space for the additions came from cuts that remove no result: M2 replay rules condensed (Table 2 still names them),
Hypothesis paragraph shortened, the intro's repeat of the test-4 numbers dropped, the cost arithmetic without E10 and
the "can each be switched off" sentence removed, the POT description shortened, Fig 2 at 0.8 of the text width.

After round 1: 14 pages (references from p. 13), abstract 295 words, number check 59/59, no overfull boxes.

## Round 2

All seven reviewers re-checked the round-1 fixes and the changed pages; the peer reread the whole report and
rescored it. No new high-severity issue; the only open high item is the title (item 7, user decision).
Check by the master: the "±1.73" added to the test-4 text is the sample standard deviation of periodic retraining's
AV@80 on Chicago over seeds 36-39 (`results/clean_test4/stats.json`, 1.726); the pooled F4/C3 ratio quoted as
"about 0.9" is 0.889 and is now computed by `check_report_numbers.py`, not typed.

| # | Reviewer(s) | Issue | Sev. | Fix | Owner | Status |
|---|---|---|---|---|---|---|
| 30 | Peer, scientific | Abstract read 0.27 / 0.77 as exact counts and gave no hint that C4 is weaker than the best retrained-only combination | med | "confirms that it needs fewer alerts ... (geometric mean ratio 0.27; ...) and ... (0.77; about 0.9 against the best retrained-only combination)"; same in the Conclusion, marked descriptive | R, C | fixed |
| 31 | Editor | Round-1 M2 condensation misdescribed the filtered rule (it scores M_{e-1} ∪ G_e, not the sample) | med | Filtered rule restated separately; VAE clause merged into the memory-size sentence | R | fixed |
| 32 | Scientific | Threats: C4 weaker than Fisher(P, P', IF) on Chicago, so H11 overstates the margin; "labelled 2 of 144 updates" imprecise | med | Sentence on C4 added; "classified only 2 of the 144 shifts it judged for F and U as anomalies" | R | fixed |
| 33 | Peer | Test-4 arithmetic means hide P's instability on Chicago | low | "Its arithmetic mean alert volume ... (periodic retraining is unstable on Chicago, ±1.73)" | R, C | fixed |
| 34 | Editor | Hypothesis lost its (i)-(iii) structure in round 1, hard to map to M3-M5 | low | (i)-(iii) restored | R | fixed |
| 35 | Math | s_surp used in the gated-update equation before its definition is referenced; Table 1 caption uses P' and P_U undefined | low | "where s_surp is the field surprisal of Eq. (score-model)"; caption defines P' and P_U | R, C | fixed |
| 36 | Editor, proofreader | Setup paragraph: test-3 candidates sentence between test 4's definition and its pilot; "the opened seeds"; "beats" vs "is better"; intro comma, bullet 4 order, bullet 5 semicolon; Related-work sentence with three claims | low | Sentences reordered, "already-used seeds", "one method beats another" throughout, related-work sentence split | R | fixed |
| 37 | Proofreader | Sec. 3.7 T sentence: parenthesis splits the clause; cost sentence "therefore" without antecedent and no test named | low | Reordered; "F4 costs 2.4 to 3.4 times as much training as periodic retraining (test 3)" | R, C | fixed |
| 38 | Figures | Fig 2 at 0.8 width too small (box text about 6.3 pt); dashed "uses of z" box crowds the latent | med | Width 0.84; "uses of z" box and arrow removed (the caption names the uses) | F | fixed |
| 39 | Figures | Fig 5 label "A" about 5 pt with the stroke through it | low | Label moved to the straight start of the arrow, above it | F | fixed |
| 40 | Math | θ* = θ̃_{e-1} in the EWC term; ΔFP not defined beyond "loss gap"; the summary types (mean ± std vs geometric mean) | low | Each is stated where used (EWC anchor, "loss gap ΔFP of Hemati et al.", captions label the summary); renaming late is risky | – | won't fix |

Space: the round-2 text added about 1.5 in and pushed the references to p. 14 (15 pages). Recovered with wording cuts
that remove no number, claim or citation: the scorer and POT sentences, the XGBoost "label-rich reference" clause, the
metrics sentence, Fig 4 and Fig 5 captions, the test-3 reduction parenthesis, the ablation intro (now one sentence for
"development system without EWC, not F or F4"), the duplicate `scoring.md` path in the text (Table 2's caption keeps
it), and the conclusion's governance sentence.

After round 2: 14 pages (references from p. 13 at 8.5 in, end on p. 14), abstract 292 words (PDF, Word-style count),
number check 61/61, no overfull boxes.

### Peer scores (skeptical peer, round 1 → round 2)

| Criterion | R1 | R2 |
|---|---|---|
| (a) Problem and motivation | 8 | 8 |
| (b) Related work and novelty | 6.5 | 7 |
| (c) Technical approach and correctness | 7.5 | 8 |
| (d) Experimental design and rigor | 8.5 | 8.5 |
| (e) Results and honest interpretation | 8.5 | 9 |
| (f) Clarity and presentation | 7 | 7.5 |
| (g) Reproducibility | 9 | 9 |
| (h) Overall | 8.5 | 8.5 |

Stop rule: no high-severity issue left that the authors can fix; the title (item 7) and exception requests 28-29
are user decisions. No round 3.

## Structure validation (2026-12-08, changelog #92)

Three read-only agents checked the report against the course's required structure: A (each component and
sub-item), B (template, font, pages, references, abstract, blank space, figures, order), C (reference count,
resolution, metadata, attribution of every method, dataset and tool). Findings and what was done:

| # | Agent | Finding | Action |
|---|---|---|---|
| 41 | A | Final system defined only in Intro and Results | §3.9 "Final system and design choices" defines F4 = Fisher(P, F, U, IF) and each input |
| 42 | A | Few alternatives or reasons for the choices | §3.9 gives the reasons (one-hot AE, FT-Transformer/MCM, retraining, VAE, MMD + ADWIN, Fisher, constants) |
| 43 | A | Literature baselines only in the repository | Development AUPRC of SFT, EWC, EWC + replay, sliding window, SEL, JEL in the text (checked claim) |
| 44 | A, C | Uncited material | Adam, AdamW, reservoir sampling, k-center, sign-flip test, bootstrap, PyTorch, scikit-learn, PyG cited; FT-Transformer at point of use; Philadelphia source |
| 45 | A, C | Related work: no streaming AD, no benchmark | Half-Space Trees and ADBench added |
| 46 | A | Intro special cases | Decay types and global/local anomalies named |
| 47 | C | Bibliography formatting | DOIs removed everywhere, arXiv numbers for workshop papers, PMLR for Thimonier, long author lists as "et al." |
| 48 | B | Underfull box p. 10 | Gone after Figure 5 moved; two mild ones remain on pp. 3-4 (figures) |
| 49 | B | 9 pt references | Kept: the template allows it, and 10 pt would exceed 14 pages |
| 50 | A | Approach shorter than Experiments | Partly: §3.9 added and repeats in §4 cut; Experiments stays longer |

After the fixes: 14 pages, 35 references (1.2 pages), abstract 293 words, number check 62/62, 0 overfull boxes,
every citation resolves and every entry is cited.

## Partner suggestions (2026-12-08, changelog #93)

| # | Suggestion | Verdict | Action |
|---|---|---|---|
| 51 | Abstract: "gain matches its injection" -> "gain reflects the design of the synthetic global anomalies" | OK: same claim, clearer (IF's gain is on the global anomalies) | Applied; abstract 293 -> 298 words |
| 52 | Setup: pilot "asked for" -> "required" 24 seeds per city | OK: the pilot's rule set that number | Applied |
| 53 | Figure 5 caption: how A and B were chosen, reworded | OK: same selection rule, clearer | Applied; to keep 14 pages the caption end became "Right: A's alert card, with F's three reason codes (largest $\ell_j$)" |
| 54 | Ablations: "lowers injected anomalies" -> "lowers the scores of injected anomalies" | OK: missing object | Applied |
| 55 | Add the repository link (setup, end of "Development runs and pre-registered tests") | Left to the user: the URL contains the name removed from the report (#91), and the repository's visibility is not known here | Not applied (user: "No link"); the report keeps "in the project repository" |
