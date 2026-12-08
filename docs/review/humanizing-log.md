# Humanizing log (brief "Report review and humanizing", Part 2, 2026-12-07)

Started after the review commit (c94052b). Tool: `academic-humanizer` (junbolian, MIT, commit 62b0a02) in
**cleanup mode**: only its Rules 1-4 and the first item of Rule 5 apply, so a sentence that matches no rule stays
verbatim. Rule 7 (strengthening hedged results) and Rule 11 (deleting seeds and script names) were not applied, as
agreed. `blader/humanizer` (MIT, commit a32f244) was not run during the edits (correction: an earlier version of
this line said it was "used as a checklist"; only the patterns it shares with `academic-humanizer` were checked). It
was run afterwards as a review-only pass; see the last section. Course policy: AI-assisted writing allowed,
no disclosure required (user, changelog #82); this log does not claim the text was written without AI help.

Protected and unchanged: numbers, results, tables, figure content, equations, symbols, citations, `references.bib`,
names, hypotheses, section structure, 10 pt font, page limits.

## Audit of the original (`check_revision.py audit`)

- Stock phrases and AI vocabulary (Rule 1): none of the remove-type candidates.
- Dashes as punctuation (Rule 3): none.
- Meta-narrative, restatement sentences, signpost runs, unreferenced paragraph openers (Rule 4): none.
- Paragraphs crowded with semicolons or asides (Rule 3): 21 flagged.
- Long sentences (54 over 35 words): Rule 8, polish mode only, so not changed.
- Coined labels without a definition: "monitoring loop" (defined by the next sentence and Fig 1), "predict-then-learn
  protocol" (defined in Sec. 4.3 "Protocol"), "retraining regime" and "old regime" (the regime terms of Hemati et
  al.). Kept.

## Changes by section

The compare was run after each section; every run reported numbers (384), citation keys (51), labels and
references (63), math (237 segments) and preamble unchanged, and qualifiers 8 -> 8.

| Section | Rule | Changes |
|---|---|---|
| Abstract | 3 | 1 semicolon joining two sentences -> full stop ("reacts late. Continual learning ...") |
| Introduction | 3 | 4 semicolons -> full stops (E-23 sentence, contribution bullets 1, 3, 5) |
| Related work | 3 | 5 semicolons -> full stops |
| Approach | 3 | 5 semicolons -> full stops ([UNK] counts, field surprisal, analyst confirmation, canary threshold, Fisher statistic) |
| Experiments | 3 | 16 semicolons -> full stops (setup, baselines, results, ablations, threats); 3 more were split, then restored after the editor's reread (below) |
| Experiments | 1 | "The gain is not just that of combining two models" -> "The gain is larger than that of combining two models" (negative parallelism; the comparison is H6) |
| Conclusion | 4.2 | "Three findings stand out." deleted (a sentence that only announces the list; "First ... Second ... Third" stays) |

Kept on purpose: semicolons that separate list items containing commas (baselines, decay shapes), that join two
halves of one point (rollback restores weights only; the gate's "otherwise"; the EWC anchor clause), and those inside
parentheses with numbers; real scoping contrasts ("not continual learning alone", "not each city on its own",
"F's view of the record, not the fused rank"); the genre lead-in "Our contributions are:".

`scripts/check_report_numbers.py`: one checked phrase followed the punctuation change ("$p_{Holm} = 0.008$). The gain
is small ..."); no number changed.

## Report items (not changed in cleanup mode)

- Abstract: "The Isolation Forest's gain matches its injection." is compressed; a clearer form ("the Isolation Forest
  helps through global anomalies, which the injection makes frequency-rare") would add words to a full page.
- Long sentences in the abstract (74 words, test-4 sentence) and the hypothesis (64 words): Rule 8 (polish mode).

## Final checks

- Compare, original vs final: all invariants hold; 307 of 340 sentences unchanged, 31 split at a former semicolon,
  1 changed, 1 removed, 0 added; qualifiers 8 -> 8.
- Compile: 14 pages, references from p. 13 (8.5 in) to p. 14, no overfull boxes.
- Abstract: 292 words (PDF, Word-style count).
- Number check: 61/61.

## Proofreader and editor reread (read-only)

| Reviewer | Item | Sev. | Action |
|---|---|---|---|
| Proofreader | Ablations intro: after the split, "Its first row" could refer to "our development system" | med | "The first row" |
| Proofreader | "This is the arm F of the tests": "This" could mean the AUPRC values | low | "This system is the arm F of the tests" |
| Proofreader | "one way to meet this" now reaches across a full stop | low | Kept (reads correctly) |
| Editor | "Elliptic. On Philadelphia both arms ..." lost the reason link | med | Semicolon restored |
| Editor | "not the sequence of tests. The candidates of test 3 ..." lost the reason link | med | Semicolon restored |
| Editor | "1.6%. On Philadelphia it makes no difference" lost the city contrast | low | Semicolon restored |
| Editor | "with it. With 80 known-bad ..." echo | low | Kept: no cleanup rule covers it |

Both confirmed "The gain is larger than that of combining two models" against H6, found no number, citation or label
change, and found no remaining AI-tell pattern (stock words, meta-narrative, restatements, cue colons, dashes).

## `blader/humanizer` review-only pass (after the title change)

Run on the whole of `report/main.tex` (abstract to conclusion, all sections), listing tells only; no text changed.
Searchable patterns were found with `grep`, the others by script (paragraph closers, repeated openings) and by reading.

| § | Pattern | Found | Verdict |
|---|---|---|---|
| 1 | Not X but Y | 10 "not ..." / "instead of" contrasts (lines 458, 459, 528, 705, 707, 724, 725, 812, 815, 839) | Keep: each corrects a belief a reader could hold (reason codes explain the fused rank; the system alone met the target; per-city results are tested) |
| 2 | One-line closers | 12 short paragraph endings | Keep: each adds a fact (a setting, a number, a figure pointer); none repeats its paragraph |
| 3-5 | Sayings, staged openers, arguing with no one | none | – |
| 6 | Forced triads | abstract "tell new normals from anomalies, explain its alerts or guard against harmful updates"; E-23 "validated, monitored and documented"; the three modules in the conclusion | Keep: each item is a distinct module or the guideline's own requirement |
| 7 | Repeated openings | "The ..." x4 in the ablations "three modules" paragraph (l. 774); "The ..." x3 in the Overview (l. 229) | Weak: one module or pipeline step per sentence; optional, not changed |
| 8 | Dashes | none (ranges use `--`) | – |
| 12-18 | AI words, inflation, vague links, -ing tails, sales language, copula avoidance | one "offers" (l. 164, Avalanche offers benchmarks) | Weak alone; literal |
| 19-20 | Bold labels, decorative headings | 5 bold run-in labels in the contribution list; "Related Work" in title case | Keep: labels name the modules; title case is the template's |
| 21-25 | Curly quotes, chatbot residue, disclaimers, self-description | "Figure X shows ..." twice | Keep: figure pointers |
| 26 | Wrong reader | not applicable (a report, not a reply) | – |

Repetition noted, not a pattern tell: the label-access caveat ("credits the continual system with its feedback, not
continual learning alone") appears in Results (l. 705) and again in the Conclusion (l. 839); kept as the conclusion's
summary.

Result: no tell strong enough to act on (no §1-§5 hit, no AI words). No change made.
