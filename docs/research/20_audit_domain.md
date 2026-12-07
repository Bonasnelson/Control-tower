# Research report 20: methods from auditing, forensic accounting and fraud analytics

Scope: methods that are not in the proposal (masked-feature MLP + continual learning + drift gate + feedback + canary).
All numbers below are **EXPLORATORY** (seeds 10-17 only, the `linear_spread` scenario, light CPU, written for this report only).
Nothing in `results/clean_test2/`, `results/test2_tuning/` or seeds 20-27 was read or used. No repository file was edited.
Scripts: `<scratchpad>/research/r20/desc.py`, `.../r20/desc2.py`, `.../r20/inj.py`
(per-experience results in `.../r20/inj_philadelphia.csv`, `.../r20/inj_chicago.csv`).

## 0. What the injected anomalies look like (this decides which domain tests can work)

From `inject_anomalies` in `src/controltower/data/payments.py`:

* **Global (group 1000)**: a real record is copied. The vendor becomes `GLOBAL ANOMALY VENDOR i` (never seen). One other categorical field
  gets an unseen value. The amount is set to `q99.9(amount) * U(2, 5)`, far into the upper tail.
  -> They can be caught by an **amount-tail** test and by a **new-vendor** test. Digit tests do not apply: each global amount is one draw from a
  uniform range, so there is no digit pattern to find.
* **Local (group 2000)**: department and **amount come from a real record of the base department**. Every other categorical field
  (vendor, contract, object code, voucher prefix, month, ...) is copied from a record of a *different* department.
  -> The amount is a genuine amount, so **no amount test can find them** (Benford, round numbers, thresholds, duplicates, tail).
  What gives them away is the **combination of fields**, above all the **department-vendor edge**. Across seeds 10-17, 63-76% (Philadelphia)
  and 83-88% (Chicago, seeds 10-11) of local anomalies have a department-vendor pair that never occurs in the whole real data set.
* The anomalies have **none of the patterns that real fraud schemes leave**: no split purchases, no amounts kept just under an approval
  limit, no duplicate invoices, no shell vendor that bills repeatedly over time, no change in a vendor's behaviour.
  So most classic forensic tests can, by construction, only add value on **real** fraud.

Base rate per experience: about 0.0022 (20 anomalies in about 9.5k records), so a useless score has AP of about 0.002-0.004.

## 1. Ranked methods

### Rank 1: Vendor-department bipartite graph, edge-novelty score ("vendor never paid by this department before")

**Idea.** Treat the payments up to the previous experience as a bipartite graph between departments and vendors. A payment over an edge that
has never been seen, or is rare, is suspicious. The vendor-master risks this targets are payments to a new or unexpected vendor and a vendor
moved across cost centres. Statistic (fitted on E1..E_{e-1}, add-half smoothing):

`s_edge(x) = -log( (c(d,v) + 0.5) / (c(v) + 1) )` (how unlikely this department is given the vendor), or
`s_vgd(x) = -log( (c(d,v) + 0.5) / (c(d) + 1) )` (how unlikely this vendor is given the department).
Fused with the amount tail by Fisher: `F = -2 sum log p_k` (rank p-values, as in `fusion.fisher`).

**(a) Injected anomalies.** Yes for locals, by construction (the vendor is copied from another department). EXPLORATORY, mean over seeds 10-17,
mean AP over E5-E10:

| Score | Phila AUPRC | Phila AP global | Phila AP local | Chicago AUPRC | Chicago AP global | Chicago AP local |
|---|---|---|---|---|---|---|
| `s_edge` (codes) | 0.168 | 0.005 | 0.326 | 0.372 | 0.093 | 0.537 |
| amount tail alone | 0.385 | 0.756 | 0.004 | 0.442 | 0.874 | 0.002 |
| Fisher(`s_edge`, tail) | 0.409 ± 0.043 | 0.432 | 0.210 | **0.663 ± 0.032** | 0.935 | 0.216 |
| Fisher(`s_vgd`, tail) | 0.517 ± 0.014 | 0.955 | 0.022 | 0.516 ± 0.023 | 0.950 | 0.023 |

For reference (clean test, not the same harness, so treat this only as an order of magnitude): Periodic retraining reaches 0.740 / 0.689, with
AP local 0.755 / 0.827. The edge score on its own is far below the neural models on local anomalies, because local anomalies differ in **all**
fields, while the edge looks at one pair only. **This detector is a special case of `oe_max` already in `src/controltower/fusion.py`**
(largest observed-vs-expected ratio over all field pairs), and of the Chow-Liu count baseline. So on the benchmark it adds **no new
information**. It adds an **auditor-readable explanation** ("vendor V has never been paid by department D; 0 of its 312 past payments"),
which `oe_max` gives only as a field-pair index. A design point: the `c(v)`-conditioned version gives a *new* vendor a low score
(`-log 0.5`), so global anomalies are lost (AP global 0.005). An auditing tool must treat "new vendor" as its own flag (see the `s_vgd` row).
The same caveat as for `tail`/`oe_max` applies: this matches how the anomalies were injected, so any gain is a secondary analysis only.

**(b) Real fraud.** High value. Billing schemes through fictitious or shell vendors, and kickbacks through a vendor that suddenly appears
in a new department, show up exactly as new or rare edges. The real data supports this: in Philadelphia 86.5% of vendors are paid by only
one of the 10 departments, and in Chicago 80.7%. Of the normal E5 records, only about 3.0% (Philadelphia) and 3.5-4.2% (Chicago) use an edge
not seen in E1-E4, so the alert load is manageable. The graph-anomaly literature (Akoglu et al., 2015) gives stronger versions:
link-prediction surprise, community change, and dense-subgraph detection for collusion.

**Cost / plug-in.** O(n) hash counts per experience, no training. Plug-in: a `CountScorer.edge_novelty` method next to `oe_max` in
`fusion.py`, kept as a secondary or explanatory detector. Better still, use it as the *explanation layer* in the analyst-feedback UI: the
alert shows the pair that drives `oe_max`, in vendor/department words. It should not be a new primary arm.

### Rank 2: Vendor profiles over time (peer-group and "change in behaviour" analysis)

**Idea.** Keep a running profile per vendor (and per department): count, median and MAD of log-amount, usual departments, object codes and
months. Score a payment by its robust deviation from its own vendor's history,
`z = |log(1+|a|) - med_v| / (1.4826 * MAD_v + 0.1)`, and fall back to the department profile when the vendor has fewer than 3 records.
Peer-group analysis (Bolton & Hand, 2001) goes further: it compares each entity's *trajectory* with the entities that used to behave like
it, and flags the moment it departs from its peers.

**(a) Injected anomalies.** Weak. EXPLORATORY: `vprof` AUPRC 0.049 (Philadelphia) and 0.040 (Chicago). Adding it to Fisher(edge, tail) helps a
little in Philadelphia (0.409 -> 0.445) and hurts in Chicago (0.663 -> 0.616). Local anomalies keep a genuine amount, which is often normal
for the copied vendor as well. Global anomalies have a new vendor and fall back to the department profile, where the tail test is already
better. Nothing in the injection changes a vendor's behaviour *over time*, so the trajectory version cannot be tested here.

**(b) Real fraud.** High value. This is the standard way practitioners spot vendor-level fraud: price inflation, a vendor whose
invoices jump in size or frequency, or a dormant vendor that becomes active again. It also fits the project's continual-learning theme,
because profiles are naturally incremental: update count, median and MAD per experience, with a decay that forgets old behaviour.

**Cost / plug-in.** Cheap (a group-by per experience). A detector in `fusion.py` (`vendor_profile`), but put it in **discussion / future work**,
not the results. The benchmark cannot measure it.

### Rank 3: Journal-entry-testing style rule layer (rules + model hybrid, ISA 240 / AU-C 240 / PCAOB practice)

**Idea.** ISA 240 (and AU-C 240, CAS 240, PCAOB AS 2401) require the auditor to test the appropriateness of journal entries and other
adjustments, to respond to the risk of management override. The standards and implementation guides list selection criteria: entries to
unrelated, unusual or seldom-used accounts; entries by unexpected users; period-end and post-closing entries; round or consistently ending
amounts; entries without descriptions. ISA 240 (Revised, effective for periods from 15 December 2026) adds a requirement about the
completeness of the journal-entry population. For payment data the matching rules are: new vendor; seldom-used (department, object code)
or (department, vendor) pair; fiscal-month-end or year-end payment; amount above an approval limit; missing contract number; negative
amount (refund or reversal).
Hybrid design: rules produce **interpretable red flags**, the model produces a **score**, and the analyst queue is ranked by the score
within rule-flagged strata (or the rule hits are fused through min-p).

**(a) Injected anomalies.** Partly. "New vendor" catches every global anomaly when the vocabulary is uncapped (Philadelphia). Under the Chicago
`max_vocab=2000` cap the anomalous vendor folds into `__OTHER__`, so the rule has to run on the raw string. "Seldom-used pair" catches most
locals (rank 1). The timing rules (month-end and so on) cannot help: the month is copied from real records.

**(b) Real fraud.** This is what auditors actually do and what regulators expect. It is the strongest argument in the report for *why* the
system keeps a human analyst and why alerts need an explanation. Debreceny & Gray (2010) found that, for all 29 organisations they
studied, journal-entry amounts departed from Benford's first-digit distribution, so rules need calibrating per entity. That supports the
project's per-experience, data-driven approach.

**Cost / plug-in.** Trivial. Best placed in the **analyst-feedback / governance layer** (`governance.py`, `feedback.py`) as red-flag tags on
alerts. Rules should not be a scored arm. Report: discussion section.

### Rank 4: Duplicate and near-duplicate payment detection

**Idea.** Exact duplicates (same department, vendor, amount and date) and near duplicates (same vendor and amount within k days; or same
vendor, date and amount with transposed digits or differing by a few cents; or same invoice number). Duplicate payments are the most common
form of recoverable error in accounts payable, and a known fraud route (pay twice, collect the refund).

**(a) Injected anomalies.** No. EXPLORATORY "never seen (dept, vendor, amount)" score: AP 0.004 in both cities (the base rate). Injected rows are
not duplicates. If anything, a local anomaly is *less* likely to duplicate an earlier row.

**(b) Real fraud.** Valuable, but it needs domain knowledge. Descriptive finding on the real data (top 10 departments): **29.1%** of
Philadelphia records and **6.7%** of Chicago records share (department, vendor, amount, date) with another record. Among payments of
at least $1,000 the figures are 9.9% and 6.1%. These are mostly *legitimate* recurring or batched payments: chemical and fuel suppliers in
Philadelphia (e.g. KEMIRA WATER SOLUTIONS, 715 such rows), and equipment rental and demolition in Chicago (e.g. HERC RENTALS, 1,125 rows). The
open data has no invoice number, so a naive duplicate test would flood the analyst. A real deployment needs invoice numbers and a whitelist
of recurring vendors.

**Cost / plug-in.** Cheap hashing. Report discussion only, plus a short descriptive table.

### Rank 5: Digit analysis: Benford first and first-two digits, last digits, round numbers, threshold avoidance

**Idea.** Nigrini's tests: compare the first-digit (or first-two-digit) frequencies with Benford, `P(d) = log10(1 + 1/d)`, using the mean
absolute deviation `MAD = (1/K) sum_d |p_obs(d) - P(d)|`. Nonconformity cutoffs are MAD > 0.015 (first digit) and MAD > 0.0022
(first-two digits) (Nigrini 2012, Table 7.1, as cited by secondary sources). The intermediate bands, about 0.006 / 0.012 for the first digit
and 0.0012 / 0.0018 for the first-two digits, are from memory and **not verified**. Other tests in the family: last-two-digit uniformity, the
round-number share, and spikes in the first-two-digit histogram just below approval limits (threshold avoidance, split purchases). These
are *population* tests, run per department or per vendor and period. They are not record scores.

**(a) Injected anomalies.** No. EXPLORATORY: a per-record score `-log P_Benford(first two digits)` gives AUPRC 0.004 / 0.006, and
"multiple of $100" gives 0.003 / 0.004 (both the base rate). There is no digit pattern in the injected anomalies.

**(b) Real fraud.** Useful as a planning or analytical procedure that points to *which department or vendor to look at* (Nigrini & Mittermaier,
1997). It is known to be unreliable when amounts are assigned, fixed fees, or capped (Durtschi et al., 2004). The real data shows exactly
that **descriptively** (top 10 departments, amounts of at least $10):

* Philadelphia overall: MAD1 = 0.0121 and MAD2 = 0.00336, so the first-two-digit test fails conformity. The cause is concentrated in
  **department 10 (Managing Director; the decaying target department A')**: MAD1 = 0.069, MAD2 = 0.0164, and 94% of amounts are whole
  dollars. Its payments are mostly "LEGAL SERVICES 0253" (28.5k of 31.2k rows) at fixed amounts of $250 (11.1k rows), $150 (6.0k) and
  $60 (4.3k). This looks like a fee schedule (payments to individual attorneys), not fraud. It is a textbook case of "Benford does not
  apply". It also explains why A' is so easy to reconstruct and so low in entropy, which matters for the paper's false-positive metric
  (`delta_fp`, `fp_ratio`). **This is a good descriptive sentence for report §4.1.**
  Other departments: 25 (MAD1 = 0.0047) and 42 (0.0058) conform closely. 28, 23, 11 and 12 have MAD1 between 0.018 and 0.024 (nonconforming).
* Chicago overall conforms closely: MAD1 = 0.0048 and MAD2 = 0.00077. The exception is the **Department of Buildings** (MAD1 = 0.066,
  94% whole dollars, 52% multiples of $100). Its payments are demolition contracts at round prices ($5,000, $4,800, $4,500), again
  structural.
* Threshold check, records in [0.95T, T) against [T, 1.05T): mostly about 1. The exception is T = $10,000, with a ratio of 1.31
  (Philadelphia) and 1.46 (Chicago). In Chicago the bin [9,500, 10,000) has 47 payments of exactly $9,999.00 and a cluster at $9,908.60.
  This is **descriptive only**. Without the cities' actual approval limits and invoice data it is *not* evidence of splitting.

**Cost / plug-in.** Negligible. Report: one descriptive paragraph or table in §4.1 (data), plus a sentence in the discussion. Not a detector.

## 2. What the continuous-auditing literature recommends (and how the project already matches it)

* Vasarhelyi & Halper (1991): continuous process auditing (CPAS at AT&T Bell Labs). This means monitoring analytics running on the live
  data stream, "audit by exception", and alarms routed to the auditor. The project's drift gate, analyst feedback and canary rollback
  follow that architecture.
* Schreyer et al. (2017, 2019): autoencoders and adversarial autoencoders on journal entries. They define *global* anomalies (rare attribute
  values) and *local* anomalies (rare combinations), which is where the injection protocol comes from, and they validated flagged entries
  with forensic accountants. Hemati, Schreyer & Borth (2022) bring this into continual learning, the benchmark used here.
* Debreceny & Gray (2010): data mining of journal entries. Digit tests flag departures in every entity, so tests need entity-specific
  baselines and auditor judgement.
* Shared recommendation: combine **rule-based red flags** (interpretable, required by the standards) with **unsupervised scores**
  (they catch new schemes), and keep the auditor in the loop. Rank 1 and rank 3 above put this into practice.

## 3. Honest bottom line

* On the **injected** benchmark, the only domain method with signal is the department-vendor edge (plus the amount tail and new vendor).
  It is already covered by `oe_max` / `tail` in `fusion.py` and the Chow-Liu baseline, and it matches how the anomalies were made.
  So it must not be claimed as a gain. Its value is **explanation**. EXPLORATORY Chicago Fisher(edge, tail) = 0.663 is close to Periodic's
  0.689 with zero training. That only confirms the injection design is count-detectable, as `fusion.py` already notes.
* Benford, round-number, threshold and duplicate tests have **no** signal on the injected anomalies (AP equals the base rate). They belong in
  the **discussion** (real fraud, future work) and as a **descriptive** finding: Philadelphia's target department A' is a fixed-fee legal
  payment stream (94% whole dollars, $250/$150/$60) that strongly violates Benford. That is legitimate and structural, and it is worth one
  sentence in §4.1.

## References (checked by web search on 2026-12-06 unless marked)

1. Hemati, H., Schreyer, M., Borth, D. (2022). Continual Learning for Unsupervised Anomaly Detection in Continuous Auditing of Financial
   Accounting Data. AAAI-22 Workshop on AI in Financial Services. arXiv:2112.13215. https://arxiv.org/abs/2112.13215
2. Schreyer, M., Sattarov, T., Borth, D., Dengel, A., Reimer, B. (2017). Detection of Anomalies in Large Scale Accounting Data using Deep
   Autoencoder Networks. arXiv:1709.05254. https://arxiv.org/abs/1709.05254
3. Schreyer, M., Sattarov, T., Schulze, C., Reimer, B., Borth, D. (2019). Detection of Accounting Anomalies in the Latent Space using
   Adversarial Autoencoder Neural Networks. 2nd KDD Workshop on Anomaly Detection in Finance. arXiv:1908.00734. https://arxiv.org/abs/1908.00734
4. Schreyer, M., Hemati, H., Borth, D., Vasarhelyi, M. A. (2022). Federated Continual Learning to Detect Accounting Anomalies in Financial
   Auditing. arXiv:2210.15051. https://arxiv.org/abs/2210.15051
5. Vasarhelyi, M. A., Halper, F. B. (1991). The Continuous Audit of Online Systems. Auditing: A Journal of Practice & Theory 10(1), 110-125.
   (The page range and title variant "Continuous Process Auditing" differ between sources.) https://raw.rutgers.edu/cabibliography.html
6. Nigrini, M. J., Mittermaier, L. J. (1997). The Use of Benford's Law as an Aid in Analytical Procedures. Auditing: A Journal of Practice
   & Theory 16(2), 52-67. https://benfordonline.net/fullreference/439
7. Nigrini, M. J. (2012). Benford's Law: Applications for Forensic Accounting, Auditing, and Fraud Detection. Wiley. (Its MAD cutoffs
   0.015 / 0.0022 are confirmed via secondary sources, e.g. https://arxiv.org/abs/2202.05237. The intermediate bands are unverified.)
8. Durtschi, C., Hillison, W., Pacini, C. (2004). The Effective Use of Benford's Law to Assist in Detecting Fraud in Accounting Data.
   Journal of Forensic Accounting 5(1), 17-34. https://digitalcommons.usf.edu/fac_publications/939/
9. Debreceny, R. S., Gray, G. L. (2010). Data mining journal entries for fraud detection: An exploratory study. International Journal of
   Accounting Information Systems 11(3), 157-181. doi:10.1016/j.accinf.2010.08.001
10. Bolton, R. J., Hand, D. J. (2002). Statistical Fraud Detection: A Review. Statistical Science 17(3), 235-255 (one listing gives 235-249).
    https://projecteuclid.org/euclid.ss/1042727940
11. Bolton, R. J., Hand, D. J. (2001). Peer Group Analysis. Technical report, Imperial College London. (Existence verified only through a
    citation in a later paper; the full text was not seen.)
12. Akoglu, L., Tong, H., Koutra, D. (2015). Graph based anomaly detection and description: a survey. Data Mining and Knowledge Discovery
    29(3), 626-688. doi:10.1007/s10618-014-0365-y
13. IAASB (2025). ISA 240 (Revised), The Auditor's Responsibilities Relating to Fraud in an Audit of Financial Statements, effective for
    periods beginning on or after 15 December 2026. https://www.iaasb.org/publications/isa-240-revised-auditor-s-responsibilities-relating-fraud-audit-financial-statements
    The extant ISA 240 / CAS 240 para. 32(a) journal-entry requirement is referenced via CPA Canada's implementation tool:
    https://www.cpacanada.ca/business-and-accounting-resources/audit-and-assurance/canadian-auditing-standards-cas/publications/journal-entry-testing-management-override-fraud
14. PCAOB (2022). Audit Focus: Journal Entries. https://pcaobus.org/resources/staff-publications/audit-focus-journal-entries
    (The year comes from memory and was not verified.) AU-C 240 (AICPA) has a parallel requirement, but its paragraph text was **not** verified.
