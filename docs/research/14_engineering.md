# 14 — Engineering: execution path, bottlenecks, safe speed-ups, compute budget

Agent 14 (High-Performance Experimentation Engineer). Read-only investigation. Evidence: code in
`scripts/run_pipeline.py`, `scripts/run_queue.py`, `src/controltower/**`; per-run CSVs `results/final/*_s?.csv`
(288 runs aggregated with `scratchpad/research/t14_timing.py`); `results/logs/final/queue.log`;
`results/logs/pipeline_runs.md`. No training was launched. A micro-benchmark was attempted but **the machine was at
100% CPU from other processes** (other agents' Python jobs), so its numbers are not used except as one qualitative
observation (Section 3.4).

---

## 1. Execution path of one run, as implemented

Entry: `run_queue.py` → one subprocess per (dataset, name, seed) →
`run_pipeline.py main()` → `torch.set_num_threads(--threads)` → load `configs/pipeline.yaml` + `configs/train.yaml[masked]`
→ `--set` overrides → `run_seed()`.

```
                       configs/pipeline.yaml  configs/train.yaml  --set overrides
                                   \               |               /
run_queue.py (4 workers x 3 thr) -> run_pipeline.py main() -> run_seed(dataset, variant, seed)
                                                                  |
 DATA ------------------------------------------------------------+---------------------------------------
  cities: load_or_prepare(city, seed=0)  -> data/processed/<city>_seed0.npz (cached; injection pool FIXED, seed 0)
          build_experiences(data, linear_spread.yaml, rng(seed)) -> 10 index arrays (seed shuffles dept pools
          and anomaly pools -> different records per experience per seed)
  elliptic: load_elliptic_cached -> data/processed/elliptic.npz ; time_step_experiences(5 steps/exp)
          to_tabular(d, exps[0])  = standardise with E1 stats (incl. future canary rows), clip +-10, 165 num fields
          labels y: 1 illicit / 0 licit / -1 unknown
  build_canary(exps, labels, 500 good, <=100 bad, rng(seed)):
          good = 500 normals of E1 (removed from E1); bad = unused injected pool (cities, 80)
          or E1 fraud held out (Elliptic, 84)
 INIT -------------------------------------------------------------------------------------------------------
  set_seed(seed); rng = default_rng(seed)           (shared by all training epochs of the run)
  model = MaskedFeatureModel(card, n_num, d=16, [256,128], z=32, mask 0.3, dropout 0.1)
  hooks = combine_hooks( ReplayBuffer(2000, rule) , [EWC(lambda,2048 samples)] , [AnalystFeedback] )
  gate  = DriftGate(reference = buf.replay_indices)          (if variant.gate)
  gov   = CanaryGovernor(good, bad, versions dir)            (all neural regimes; rollback only if variant.rollback)
 STREAM: for e = 1..10 ---------------------------------------------------------------------------------------
   e>=2 ─► [M1 score]   s = score_records(model, E_e)   field surprisal = F forward passes per record
            │            (F = 7+1 Phil, 6+1 Chic, 165 Elliptic) -> raw_auprc
            ├► [M4 rerank] z(E_e), z(N) via embed(); eps = 1% quantile of 2000 random-pair dists (with
            │            replacement); kNN(1) on N (last 2000 confirmed normals) -> s' = s*(1-0.5*near)
            │            -> auprc, R@1%, alert_volume@80% recall, saved to scores/<run>.npz
            └► [M4 review] top 1% of s' -> verdict = labels (simulated analyst); per-field surprisal of alerts
                         (reason codes); confirmed normals appended to N (acts from E_{e+1} in rerank,
                         but enters the replay set of THIS experience's training)
   [M3 gate.assess(model, e, E_e, s)]   (e>=2 and |ref|>=2; else "first")
         ref = M_{e-1} (replay buffer); s_ref = score_records(ref)  (in-sample: ref was trained on)
         tau = Q99(s_ref); breadth = mean(s > tau)
         MMD^2 + 200 permutations on embed(1000 ref) vs embed(1000 new)  (2000x2000 kernel, numpy)
         ADWIN on 250-record chunk means of shuffled s_ref then s_new
         decision -> keep = E_e  or  E_e \ {s > tau}
   [M1/M2 train_experience(model, keep, 30 epochs, fresh Adam, bs 256)]
         every epoch: order = rng.permutation(keep ∪ M_{e-1} ∪ N_e)   (concat; duplicates allowed)
         loss = masked CE/SE (+ 0.5*lambda*sum F(θ-θ*)^2 per step if EWC)
         after: ReplayBuffer.after_experience(model, keep)  (reservoir / diversity / high_error / filtered)
                EWC.after_experience: Fisher on 2048 of keep (bs 64), anchor θ* = CURRENT (possibly
                to-be-rejected) weights
   [M5 gov.commit(model)]  score 500 good + bad -> t = Q99(good) (or fixed), R_c
         R_c < R_acc - 0.05 and rollback on -> load_state_dict(accepted)   else accept:
         deepcopy state_dict + torch.save(versions/<run>_v<e>.pt)   (~3–7 MB each; 2,144 files, 11 GB)
   row -> CSV (train_seconds, gate_seconds, seconds cumulative)
 END: <run>.csv, <run>_audit.json (gate reports, reviews w/ reason codes, canary log), scores/<run>.npz,
      line in results/logs/pipeline_runs.md
 Baseline regimes in the same loop: sel/jel/window/quarterly = fresh model (torch.manual_seed(seed*1000+e))
 trained on a window AFTER scoring; iforest/xgboost refit on E_1..E_{e-1} before scoring (no torch model).
```

### 1.1 Code vs. `report/main.tex` §3 (Approach)

| # | Report says | Code does | Severity |
|---|---|---|---|
| D1 | §3 M3: breadth is "about 0.01 for an unchanged stream" | `tau` is the 99th pct of surprisal on the **replay buffer, which the model has just trained on** (in-sample), so new data sits higher. Measured breadth in `*_full_*` runs: **stable** decisions mean 0.082 (Phil), 0.108 (Chic); regime_change mean 0.08–0.15; Elliptic 0.04–0.06. So β = 0.05 is crossed almost whenever MMD/ADWIN fires → "regime_change" dominates (Chic 22 of 45 gate decisions). | **High** (text claim false; gate calibration issue for M3 audit) |
| D2 | §3 Learning: "θ* is the snapshot of the parameters after the latest experience"; rollback "restores the weights only; ... EWC statistics keep what they gathered" | `EWC.after_experience` runs inside `train_experience`, **before** the canary decision, so after a rollback the anchor θ* is the **rejected** weights; the next experience's penalty pulls the restored model toward the version the canary rejected. Text is technically consistent but hides this effect; relevant to "Ours+EWC" (0.6/0.0 rollbacks). | Medium |
| D3 | §3 Scoring: latent kNN uses reference R "subsampled to at most 20,000"; IF "fitted on R" | Scoring ablation calls `fused()`, which splits the ≤20k reference in half: kNN on ≤10k, the other half calibrates percentile ranks; IF in the ablation uses `iforest_scores` with the **50,000** cap (as stated in §4 Baselines, line 623). | Low |
| D4 | §3 M4: ε from "2,000 random pairs of records of E_e" | Pairs drawn with replacement (`rng.integers`), self-pairs (distance 0) possible, ~0.2 expected per draw; negligible. | Negligible |
| D5 | §3 Learning: Eq. replay uses N_e "up to and including E_e" | Matches (review happens before training). Note the asymmetry: N_e enters training at E_e but re-ranking only uses N_{e-1}. Consistent with text. | OK |
| D6 | Overview order M1→M4→M3→M1/M2→M5 | Matches. Gate gets raw (pre-rerank) scores, as Eq. gated says s_surp. | OK |
| D7 | (Experiments) "seed changes injected-anomaly draws" | The injected **pool** is fixed (`load_or_prepare(..., seed=0)`); the seed only changes which pool records enter which experience, which normals are in which experience, canary sampling and init. Worth wording precisely. | Low |
| D8 | Elliptic standardised "with E1 stats" | `to_tabular(d, exps[0])` is called **before** `build_canary`, so E1 stats include the canary rows (unlabelled stats only, no label leak). | Negligible |

---

## 2. Where the time goes (evidence)

Mean wall-clock per run under the Week-4 layout (4 workers × 3 threads on 12 logical / **6 physical** cores).
`other` = total − train − gate = scoring + re-rank + review + canary + checkpoint save.

| Dataset / run | total min | train s | gate s | other s | other share |
|---|---|---|---|---|---|
| Phil full | 17.1 | 979 | 12 | 37 | 4% |
| Chic full | 13.7 | 789 | 10 | 25 | 3% |
| **Elliptic full** | 36.0 | 1188 | 92 | **877** | **41%** |
| Elliptic replay (no modules) | 34.3 | 1187 | 0 | 871 | 42% |
| Phil / Chic / Ell full_ewc | 24.0 / 19.4 / 38.4 | | | | |
| Phil / Chic / Ell ewc_replay | 23.0 / 18.7 / 40.8 | | | | |
| Phil / Chic / Ell quarterly | 30.1 / 24.1 / 56.0 | | | | |
| Phil / Chic / Ell window | 35.7 / 28.5 / 64.0 | | | | |
| Phil / Chic / Ell **JEL** | **74.0 / 59.7 / 117.7** | | | | |
| iforest / xgboost (all) | 0.1–1.0 | | | | |

Totals: 288 runs = **111.6 run-hours**; the 273-job grid ran 00:18 Dec 4 → 03:23 Dec 5 = **27.1 h wall** (≈4.1×
effective parallelism); the 15 post-hoc `full_ewc` jobs took 1 h 52 min.

Findings:
1. **Cities: training is 95–97% of a run.** Training cost is ~linear in records×epochs: SFT 664 s → replay 795 s
   (+2,000 replay rows/exp) → EWC +replay 1,099 s (Chic). The per-step EWC penalty (Python loop over ~20 parameter
   tensors, every step) adds ~+35% training time (`sft` 664 s → `ewc` 903 s, Chicago).
   The cost per step is dominated by the categorical output heads (`Linear(256, 3598)` vendor + `Linear(256,1939)`
   contract on Phil; sum of cardinalities ≈ 5.8k), not by the encoder.
2. **Elliptic: scoring is ~41% of a run.** `field_scores` runs **165 full forward passes** per record (one per
   masked field). Scored per run ≈ 173k stream records + 10×584 canary + 9×2,000 gate reference + alerts ≈ 200k
   records × 165 passes. Independent confirmation: the Elliptic scoring ablation (re-score only, no training) took
   17–22 min per seed vs. ~2 min for cities (`queue.log` lines 536–548).
3. **The gate is cheap** (1–1.5 s/exp cities, ~10 s/exp Elliptic, mostly the reference re-scoring); the MMD
   permutation test (2000×2000 kernel, 200 permutations as one matrix product) is not a bottleneck.
4. **Data loading is already cached** (`data/processed/*.npz`; Elliptic npz 41 MB). Caching more data would save
   seconds, not minutes.
5. **Fresh-model baselines are quadratic**: JEL trains on 478k (Phil) / 1.18M (Elliptic) record-passes×30 epochs;
   JEL alone is ~37% of the main-comparison compute.
6. **Contention**: the last Elliptic `full_ewc` jobs, running with fewer neighbours, took 25.8 min vs. 42–44 min for
   the same job under full load (queue.log) → per-run slowdown ≈1.6× under 4×3 on 6 physical cores. Week-3 runs
   (3 procs × 3 thr) gave per-seed times similar to Week-4 (18–20 min Phil/Chic), so 4×3 still bought throughput.
   The optimal layout was never measured on an idle machine.

---

## 3. Safe speed-ups (no change of scientific meaning unless flagged)

Ranked by (saving × safety). "Bit-identical" = same numbers; "numerically equivalent" = float rounding only, must be
checked against a saved checkpoint before mixing with old results.

### 3.1 Re-score saved artefacts instead of retraining (zero training cost) — **do first**
* `results/final/scores/*.npz` (121 MB) hold every experience's indices and final scores → any **metric-only** change
  (AV at 70/90% recall, other alert budgets, bootstrap CIs, per-anomaly-type recall) needs no model at all.
* `results/final/versions/*.pt` (2,144 checkpoints, 11 GB) hold every accepted version; the model in effect for E_e
  is the last accepted ≤ E_{e-1} (the canary log in `_audit.json` gives it; `run_scoring_ablation.py` already
  implements this lookup and checks it reproduces `raw_auprc`). Valid for: new **scoring functions**, new
  **re-ranking rules** (feedback re-rank depends only on model + confirmed normals, both reconstructible), score
  calibration/fusion. **Not valid** for anything that changes the training data, the gate decision, the canary
  rule or EWC (those change later weights).
* **Retrain-period sensitivity for free**: `off`-variant fresh-model runs never roll back, so every JEL version
  (fresh model on E_1..E_e) is saved. A "retrain every k experiences" baseline for any k is obtained by scoring
  E_{e+1} with JEL's version from the last refresh point. This is a different random realisation from the existing
  `quarterly` run (that run consumed the shared `rng` differently) but the same procedure. Directly relevant to the
  unsupported hypothesis ("fewer alerts than scheduled retraining"). Cost: scoring only (cities ~2 min/run,
  Elliptic ~20 min/run).

### 3.2 Cheaper field-surprisal scoring (Elliptic 41% → ~10% of run time; estimated, not measured)
* **Skip unused heads (bit-identical in practice)**: when field j is masked only head j (or the numeric head) is
  needed, but `forward` evaluates all heads in every one of the F passes. Cities: saves ~6/7 of head FLOPs in
  scoring; but scoring is only 3–4% of city runs → small gain.
* **First-layer decomposition (numerically equivalent)**: the encoder's first `Linear` acts on flattened tokens, so
  pre-activation with field j masked = base + W_j(u_j − t_j). All F masked pre-activations cost ≈2 passes instead of
  F. For Elliptic the first layer is ≈85% of per-pass FLOPs (2640×256 of ~790k MACs) → scoring ≈5–6× faster,
  ≈12 min saved per Elliptic run (≈30%). Must be validated: AUPRC identical to 3 decimals on 2–3 saved checkpoints.
* Batch the F masked copies into one forward (n·F rows) to cut Python overhead — same FLOPs, fewer calls.

### 3.3 Training-side (numerically equivalent)
* EWC penalty with one flattened vector or `torch._foreach_*` instead of a per-tensor Python loop every step:
  targets the ~35% EWC overhead (est. saving 10–20% of an EWC run; unmeasured).
* Pre-convert `data.cat/num` to torch tensors once and index tensors instead of `torch.as_tensor(np_array[b])` per
  batch (small).
* Do **not** change epochs, batch size, lr, or use sampled softmax for the 3.6k-way vendor head — those change the
  model.
* Caveat for every change in 3.2/3.3 and for thread changes: results are not bit-identical to seeds 0–4 runs; fine
  for fresh-seed runs as long as **all** arms of a comparison use the same code (record it in the code manifest).

### 3.4 Scheduling / thread layout
* 4 workers × 3 threads = 12 threads on **6 physical cores** (hyper-threads). The model is small (bs 256, 128–256
  wide layers): intra-op threading scales poorly, process parallelism scales better. Hypothesis (unmeasured):
  6 × 1 or 6 × 2 gives more throughput than 4 × 3. Measure on an **idle** machine for ~2 min (one experience, 2
  epochs, three layouts) before the final run. Observation under load: a single-process step took ~0.1 s at 1
  thread but >1.6 s at 3 threads when the CPU was already saturated by other processes — multi-threaded torch
  degrades badly under oversubscription, so **never run experiments while other heavy jobs are on the machine**
  (during this investigation the CPU was at 100% from other agents).
* **Longest-job-first ordering**: put Elliptic JEL/window/quarterly at the front of the queue (today JEL is
  deliberately last), so the 2-h Elliptic JEL does not form the tail. Reduces makespan of a final run by up to ~1.5 h.
* Elliptic dominates every neural pass (36–118 min); if a step only needs cities (screening), skip Elliptic.
* `--no-scores` is not worth it (scores are needed); checkpoints could be saved only for the final configuration
  if disk matters (each run writes 30–70 MB).

### 3.5 Screening shortcuts (change what is measured — use only for screening, never for reported numbers)
* **Early elimination inside a run**: injected anomalies start at E5; per-experience AUPRC is logged as it happens.
  A candidate that is clearly below the reference (e.g. mean AUPRC on E5–E7 below the reference's by more than the
  reference's seed SD) can be killed after ~E7 (≈60–65% of its cost). Risk: E9/E10 drift effects are missed.
* **Successive halving across seeds**: run seed A for all candidates on both cities, keep the top half, then seed B.
* **Reduced epochs (e.g. 10 instead of 30)**: ~3× cheaper training, but changes convergence, EWC Fisher, canary
  rollbacks (rollback counts depend on how far each update moves). Only usable if a rank-agreement check on known
  configs (e.g. `full`, `full_ewc`, `ewc_replay` at 10 vs 30 epochs, seed 0) shows the same ordering; that check
  itself costs ~1 h. Probably not worth it in this calendar.
* **Screen on seeds 0–1** (contaminated but already computed): reference arms (`full`, `full_ewc`, `ewc_replay`,
  `quarterly`, `jel`) then cost nothing; only the candidates run. Validation/final then on fresh seeds.

---

## 4. Compute budget (Week-4 per-run means, 4 workers × 3 threads, no speed-ups)

Per-run minutes (Phil / Chic / Ell): ours-like 17–24 / 14–19 / 36–38; ewc_replay 23 / 19 / 41;
quarterly 30 / 24 / 56; window 36 / 29 / 64; JEL 74 / 60 / 118; IF+XGB ≈1 total.

| Block | Runs | Run-min | Wall (4 workers) | Notes |
|---|---|---|---|---|
| (a) Screening: 5 cand × 2 cities × 2 seeds | 20 | 20 × ~21.5 = 430 (up to ~600 for diversity-like candidates) | **≈2.0 h** (2.5–3 h worst) | Refs free if seeds 0–1 reused; +~1.5 h if refs rerun on fresh seeds |
| (b) Validation: 3 cand × 3 datasets × 3 seeds | 27 | 3 × 3 × ~81 = 730 | **≈3.3 h** | + references on the same fresh seeds (full_ewc, ewc_replay, quarterly: 3 × (81+83+110) = 820 run-min) → **≈7 h total** |
| (c) Final, 5 fresh seeds: 1 method + EWC+replay + periodic + JEL + IF + XGB | 30+30 small | 405 + 415 + 550 + 1,260 + 8 ≈ 2,640 | **≈11–12 h** (JEL first) | + ours (no EWC), replay, window, SEL for the full table: +~1,580 run-min → **≈18 h** |
| With 3.1 re-scoring for periodic variants | | −550 (quarterly derived from JEL) | −2.3 h | Only if the report accepts the "derived from JEL checkpoints" realisation |
| With 3.2 Elliptic scoring speed-up | | ≈ −12 min per Elliptic neural run | −1.5 to −2.5 h on (c) | Needs ~2 h of implementation + equivalence check |

**Total realistic plan: (a) 2 h + (b) ~7 h + (c) 12–18 h ≈ 21–27 h of machine time**, i.e. three nights, which
is about the same as the whole Week-4 grid (27 h).

### Realism within ~6 calendar days (Dec 5 → Dec 11, report finalisation in Week 5)
* Day 1 (Dec 5–6): implement candidates + tests; screening (a) overnight-short (2 h) — or same evening.
* Day 2 (Dec 6–7): validation (b) ~7 h (daytime or overnight).
* Day 3 night (Dec 7–8): final (c) minimal set ~12 h overnight; full table set needs ~18 h (night + morning).
* Days 4–6: tables, report, buffer for one failed/re-run night.
* Constraints: one overnight slot per block; **nothing else heavy on the machine** during runs; any code change after
  (c) starts invalidates comparability, so freeze code (code manifest) before (b). If (c) must include the full
  baseline table on fresh seeds, drop (b) to 2 seeds or skip Elliptic in (b) (Elliptic is ~45% of every neural
  triplet and every method is at ~0.08 AUPRC there, so it rarely discriminates candidates).
* Not realistic in the window: re-running all ablations (B1–B8, ~10 h) on fresh seeds, reduced-epoch screening with a
  proper rank-agreement study, and anything Elliptic-graph-based (future work).

---

## 5. Files
* Timing aggregation script: `<scratchpad>\research\t14_timing.py`
* Aborted micro-benchmark (machine saturated): `<scratchpad>\research\t14_bench.py`
