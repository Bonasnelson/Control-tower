"""Every reported table and figure of the final runs, from the result files only (mean ± std over seeds).

    python scripts/make_tables.py                          # results/final -> report/tables, report/figures, results/tables
    python scripts/make_tables.py --run-dir results/pipeline --tables-dir results/tables/week3 --no-report

Inputs: <run-dir>/<dataset>_<name>_s<seed>.csv (+ _audit.json) from scripts/run_pipeline.py and
<run-dir>/scoring_<dataset>_full_s<seed>.csv from scripts/run_scoring_ablation.py.

Per run (dataset, name, seed), metrics are averaged over the scored experiences that contain known fraud (E2-E10);
canary recall is averaged over all experiences; rollbacks, records kept out by the gate and training time are summed.
Tables then give mean ± std over seeds (sample std, ddof = 1). A value the files do not contain is printed as "–":
nothing is filled in or estimated. Ablations compare against ``full`` on the same seeds (0-2).

Outputs:
* report/tables/{stream,main,secondary,cost,hypothesis,ablations,scoring}.tex  (\\input in report/main.tex)
* report/figures/{auprc_per_experience,alert_volume}.pdf
* results/tables/{main,secondary,cost,hypothesis,ablations,scoring}.md, runs.csv (one row per run), numbers.json
* results/tables/chance.json: chance-level AUPRC per dataset (share of fraud among the labelled records of each scored
  experience, averaged like the runs), computed once from the data (``--chance``) and reused; the main table prints
  it as a "random ranking" row (a random ranking alerts 80% of the records to reach 80% recall)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("philadelphia", "chicago", "elliptic")
DS_LABEL = {"philadelphia": "Philadelphia", "chicago": "Chicago", "elliptic": "Elliptic"}
METHODS = {  # name -> label, in table order
    "full": "Ours (gate + feedback + canary)",
    "full_ewc": "Ours + EWC (post hoc)",  # user exception after the freeze; shown only if its runs exist
    "replay": "Fine-tuning + replay (v1)", "sft": "Fine-tuning (SFT)",
    "ewc": "EWC", "ewc_replay": "EWC + replay", "quarterly": "Periodic retraining (every 3 exp.)",
    "window": "Sliding window (last 3 exp.)", "sel": "SEL (last exp.)", "jel": "JEL (all exp.)",
    "iforest": "Isolation Forest", "xgboost": "XGBoost (delayed labels)",
}
ABLATIONS = [  # (number, title, [(name, label)]) ; ``full`` is the reference of every block
    (1, "Drift gate", [("no_gate", "no gate (always update)")]),
    (3, "Replay buffer", [("buf_diversity", "diversity rule"), ("buf_high_error", "high-error rule"),
                          ("buf_filtered", "filtered rule"), ("buf1000", "random, 1,000"), ("buf4000", "random, 4,000")]),
    (4, "EWC strength", [("ewc1e3", r"$\lambda=10^3$"), ("ewc1e4", r"$\lambda=10^4$"), ("ewc1e5", r"$\lambda=10^5$")]),
    (5, "Analyst feedback", [("no_feedback", "no feedback"), ("fb_budget0005", "budget 0.5\\%"),
                             ("fb_budget002", "budget 2\\%")]),
    (6, "Mask ratio", [("mask015", r"$\rho=0.15$"), ("mask05", r"$\rho=0.5$")]),
    (7, "Threshold calibration", [("fixed_threshold", "fixed (set at $E_1$)")]),
    (8, "Canary rollback", [("no_rollback", "no rollback")]),
]
ABL_SEEDS = (0, 1, 2)
SCORERS = {"recon_error": "Reconstruction error", "field_surprisal": "Field surprisal (ours)",
           "latent_distance": "Latent $k$-NN distance", "isolation_forest": "Isolation Forest",
           "fused": "Fused (mean percentile rank)"}
OURS = {"full": "Ours", "full_ewc": "Ours + EWC"}  # systems checked against the hypothesis
FIG_METHODS = ("full", "replay", "quarterly", "jel", "iforest", "xgboost", "full_ewc")  # append only: colour by position
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")  # fixed order
RUN_RE = re.compile(r"^(?P<dataset>philadelphia|chicago|elliptic)_(?P<name>.+)_s(?P<seed>\d+)\.csv$")
METRICS = ("auprc", "recall_at_1pct", "alert_volume", "false_alerts_budget", "canary_recall", "rollbacks",
           "excluded", "train_min", "buffer_mb", "labels_used")


# ---------------------------------------------------------------- per-run summaries
def summarise_run(df: pd.DataFrame, audit: dict | None) -> dict:
    scored = df[(df["experience"] >= 2) & (df["n_fraud"] > 0)]
    col = lambda frame, c: frame[c].astype(float) if c in frame else pd.Series(dtype=float)
    mean = lambda frame, c: float(col(frame, c).mean()) if c in frame and col(frame, c).notna().any() else np.nan
    out = {m: mean(scored, m) for m in ("auprc", "recall_at_1pct", "alert_volume", "false_alerts_budget")}
    out["canary_recall"] = mean(df, "canary_recall")
    out["rollbacks"] = float((df["canary_decision"] == "rolled_back").sum()) if "canary_decision" in df else np.nan
    if "canary_decision" in df and (df["canary_decision"] == "n/a").all():
        out["canary_recall"] = out["rollbacks"] = np.nan
    out["excluded"] = float(df["gate_n_excluded"].fillna(0).sum()) if "gate_n_excluded" in df else np.nan
    out["train_min"] = float(df["train_seconds"].sum() / 60) if "train_seconds" in df else np.nan
    out["labels_used"] = float(df["labels_used_total"].dropna().iloc[-1]) if (
        "labels_used_total" in df and df["labels_used_total"].notna().any()) else np.nan
    bm = (audit or {}).get("buffer_mb")
    out["buffer_mb"] = float(bm) if bm is not None else np.nan
    return out


def load_runs(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per run, all per-experience rows)."""
    summaries, rows = [], []
    for f in sorted(run_dir.glob("*.csv")):
        m = RUN_RE.match(f.name)
        if not m or f.name.startswith("scoring_") or "_quick" in f.name:
            continue
        df = pd.read_csv(f)
        a = Path(str(f)[:-4] + "_audit.json")
        audit = json.loads(a.read_text(encoding="utf-8")) if a.exists() else None
        key = {"dataset": m["dataset"], "name": m["name"], "seed": int(m["seed"])}
        summaries.append(key | summarise_run(df, audit) | {"file": f.name})
        rows.append(df.assign(name=m["name"], seed=int(m["seed"]), dataset=m["dataset"]))
    runs = pd.DataFrame(summaries, columns=["dataset", "name", "seed", *METRICS, "file"])
    return runs, (pd.concat(rows, ignore_index=True) if rows else pd.DataFrame())


def aggregate(runs: pd.DataFrame, seeds=None) -> pd.DataFrame:
    r = runs if seeds is None else runs[runs["seed"].isin(seeds)]
    if r.empty:
        return pd.DataFrame()
    g = r.groupby(["dataset", "name"])
    out = g[list(METRICS)].agg(["mean", "std"])
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    out["n_seeds"] = g["seed"].nunique()
    out["seeds"] = g["seed"].apply(lambda s: ",".join(map(str, sorted(s.unique()))))
    return out.reset_index()


# ---------------------------------------------------------------- formatting
def fmt(mean: float, std: float, digits: int = 2, latex: bool = True, pct: bool = False) -> str:
    if mean is None or not np.isfinite(mean):
        return "–"
    k = 100 if pct else 1
    m = f"{mean * k:.{digits}f}"
    if std is None or not np.isfinite(std):
        return f"${m}$" if latex else m
    s = f"{std * k:.{digits}f}"
    return f"${m} \\pm {s}$" if latex else f"{m} ± {s}"


def cell(agg: pd.DataFrame, ds: str, name: str, metric: str, latex: bool, digits: int = 2, pct: bool = False):
    row = agg[(agg["dataset"] == ds) & (agg["name"] == name)] if not agg.empty else agg
    if row.empty:
        return "–"
    return fmt(row[f"{metric}_mean"].iloc[0], row[f"{metric}_std"].iloc[0], digits, latex, pct)


def seeds_note(agg: pd.DataFrame, names) -> str:
    sub = agg[agg["name"].isin(names)] if not agg.empty else agg
    if sub.empty:
        return "no runs yet"
    s = sorted(set(sub["seeds"]))
    return f"seeds {s[0]}" if len(s) == 1 else "seed sets differ per row: see results/tables/*.md"


def latex_table(label: str, caption: str, header: list[str], groups: list[str] | None, body: list[list[str]],
                align: str) -> str:
    lines = ["% generated by scripts/make_tables.py: do not edit by hand", r"\begin{table}[t]", r"\centering\small",
             r"\setlength{\tabcolsep}{3.5pt}", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             r"\begin{adjustbox}{max width=\linewidth}",  # shrinks only a table wider than the text
             rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    if groups:
        lines.append(" & ".join(groups) + r" \\")
    lines += [" & ".join(header) + r" \\", r"\midrule"]
    for row in body:
        lines.append(r"\midrule" if row == ["MIDRULE"] else " & ".join(row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{table}", ""]
    return "\n".join(lines).replace("–", "--")  # LaTeX en dash for missing cells


def md_table(title: str, header: list[str], body: list[list[str]], note: str = "") -> str:
    clean = lambda s: re.sub(r"\$|\\pm|\\%|\\\\|\{|\}|\\lambda|\\rho|\\textbf", lambda m: {
        "\\pm": "±", "\\%": "%", "\\lambda": "λ", "\\rho": "ρ"}.get(m.group(0), ""), s).replace("  ", " ")
    out = [f"# {title}", "", "| " + " | ".join(map(clean, header)) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(map(clean, r)) + " |" for r in body if r != ["MIDRULE"]]
    return "\n".join(out + ["", note, ""]) if note else "\n".join(out + [""])


# ---------------------------------------------------------------- tables
def two_metric_table(agg, names, labels, m1, m2, latex, d1=2, d2=2, pct2=False):
    body = []
    for n in names:
        row = [labels[n]]
        for ds in DATASETS:
            row += [cell(agg, ds, n, m1, latex, d1), cell(agg, ds, n, m2, latex, d2, pct2)]
        body.append(row)
    return body


def chance_levels(seeds=(0, 1, 2, 3, 4)) -> dict:
    """Chance-level AUPRC per dataset from the data: experiences and canary hold-out rebuilt as in the runs."""
    import importlib.util
    from controltower.governance import build_canary
    spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "scripts" / "run_pipeline.py")
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    pcfg = rp.load_yaml(ROOT / "configs" / "pipeline.yaml")
    out = {}
    for ds in DATASETS:
        per_seed = []
        for seed in seeds:
            data, exps, y, _ = rp.load_dataset(ds, pcfg, seed)
            c = pcfg["canary"]
            _, _, exps, _ = build_canary(exps, y, c["n_good"], c["max_bad"], np.random.default_rng(seed))
            vals = [(y[i] == 1).sum() / (y[i] >= 0).sum() for i in exps[1:] if (y[i] == 1).any()]
            per_seed.append(float(np.mean(vals)))
            if ds == "elliptic":  # experiences do not depend on the seed
                break
        out[ds] = {"auprc": float(np.mean(per_seed)), "alert_volume": 0.8, "seeds": len(per_seed)}
    return out


def build(run_dir: Path, report_dir: Path | None, tables_dir: Path, figures: bool = True,
          chance: dict | None = None) -> dict:
    runs, per_exp = load_runs(run_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(tables_dir / "runs.csv", index=False)
    agg = aggregate(runs)
    names = [n for n in METHODS if not agg.empty and n in set(agg["name"])]
    src = f"\\texttt{{{run_dir.relative_to(ROOT).as_posix() if run_dir.is_relative_to(ROOT) else run_dir.name}}}"
    out: dict[str, tuple[str, str]] = {}
    grp = [""] + [rf"\multicolumn{{2}}{{c}}{{{DS_LABEL[d]}}}" for d in DATASETS]

    # main: AUPRC and alert volume at equal recall
    hdr = ["Method"] + ["AUPRC", r"AV@80\%"] * 3
    for latex in (True, False):
        body = two_metric_table(agg, names, METHODS, "auprc", "alert_volume", latex, pct2=True, d2=1)
        if chance:
            row = ["Random ranking (chance level)"]
            for ds in DATASETS:
                c = chance.get(ds)
                row += [fmt(c["auprc"], np.nan, 3, latex), fmt(c["alert_volume"], np.nan, 1, latex, True)] if c else ["–", "–"]
            body = body + [["MIDRULE"], row]
        if latex:
            out["main"] = (latex_table(
                "tab:main", "Main comparison over the experiences with known fraud ($E_5$--$E_{10}$ for the cities, "
                "$E_2$--$E_{10}$ for Elliptic), mean $\\pm$ std "
                f"over {seeds_note(agg, names)}. AV@80\\%: share of an experience's records (\\%) that must be "
                f"alerted to catch 80\\% of its known fraud (lower is better). Source: {src}.",
                hdr, grp, body, "l" + "cc" * 3), "")
        else:
            out["main"] = (out["main"][0], md_table("Main comparison: AUPRC and alert volume at 80% recall (%)",
                                                   [h.replace(r"\%", "%") for h in hdr[:1]] + [
                                                       f"{DS_LABEL[d]} {m}" for d in DATASETS for m in ("AUPRC", "AV@80%")],
                                                   body, "Seeds per row: " + "; ".join(
                                                       f"{METHODS[n]}: {s}" for n, s in
                                                       agg[agg["name"].isin(list(METHODS))]
                                                       .drop_duplicates("name").set_index("name")["seeds"]
                                                       .reindex(list(METHODS)).dropna().items())))
    # secondary: recall at the 1% budget, false alerts in the budget
    hdr2 = ["Method"] + [r"R@1\%", "FA@1\\%"] * 3
    for latex in (True, False):
        body = two_metric_table(agg, names, METHODS, "recall_at_1pct", "false_alerts_budget", latex, d2=0)
        if latex:
            tex = latex_table("tab:secondary", "Recall within the 1\\% alert budget (R@1\\%) and false alerts in that "
                              f"budget per experience (FA@1\\%), mean $\\pm$ std over {seeds_note(agg, names)}. "
                              f"Source: {src}.", hdr2, grp, body, "l" + "cc" * 3)
        else:
            out["secondary"] = (tex, md_table("Recall@1% and false alerts in the 1% budget",
                                              ["Method"] + [f"{DS_LABEL[d]} {m}" for d in DATASETS
                                                            for m in ("R@1%", "FA@1%")], body))
    # cost and governance
    hdr3 = ["Method"] + ["Train (min)", "Rollbacks"] * 3
    for latex in (True, False):
        body = two_metric_table(agg, names, METHODS, "train_min", "rollbacks", latex, d1=0, d2=1)
        if latex:
            tex = latex_table("tab:cost", "Total training time over the 10 experiences (minutes, CPU, runs in "
                              "parallel) and canary rollbacks per run, mean $\\pm$ std. Rollbacks are counted only "
                              "for our system and its ablations; the other neural methods measure the canary but never "
                              f"roll back, and the model-free baselines have none. Source: {src}.",
                              hdr3, grp, body, "l" + "cc" * 3)
        else:
            out["cost"] = (tex, md_table("Training time (min) and canary rollbacks",
                                         ["Method"] + [f"{DS_LABEL[d]} {m}" for d in DATASETS
                                                       for m in ("train min", "rollbacks")], body,
                                         "Buffer memory (MB) per run: " + json.dumps(
                                             {f"{r.dataset}/{r.name}": r.buffer_mb_mean for r in agg.itertuples()
                                              if np.isfinite(r.buffer_mb_mean)})))

    # hypothesis: our alert volume vs periodic retraining, paired by seed
    hyp_rows, hyp_num = [], {}
    ours_names = [n for n in OURS if n in set(runs["name"])] or ["full"]
    for ds, ours in [(ds, n) for ds in DATASETS for n in ours_names]:
        a = runs[(runs["dataset"] == ds) & (runs["name"] == ours)].set_index("seed")["alert_volume"]
        for other in ("quarterly", "window"):
            b = runs[(runs["dataset"] == ds) & (runs["name"] == other)].set_index("seed")["alert_volume"]
            both = pd.concat([a, b], axis=1, keys=["full", "other"]).dropna()
            d = both["full"] - both["other"]
            rec = {"n": int(len(d)), "full": float(both["full"].mean()) if len(d) else np.nan,
                   "other": float(both["other"].mean()) if len(d) else np.nan,
                   "diff_mean": float(d.mean()) if len(d) else np.nan,
                   "diff_std": float(d.std()) if len(d) > 1 else np.nan, "full_lower": int((d < 0).sum())}
            hyp_num[f"{ds}/{other}" if ours == "full" else f"{ds}/{ours}/{other}"] = rec
            hyp_rows.append([DS_LABEL[ds]] + ([OURS[ours]] if len(ours_names) > 1 else []) + [
                             METHODS[other], fmt(rec["full"], np.nan, 1, True, True),
                             fmt(rec["other"], np.nan, 1, True, True),
                             fmt(rec["diff_mean"], rec["diff_std"], 1, True, True),
                             f"{rec['full_lower']}/{rec['n']}" if rec["n"] else "–"])
    hh = ["Dataset"] + (["System"] if len(ours_names) > 1 else []) + [
        "Periodic baseline", r"AV ours (\%)", r"AV baseline (\%)", r"Paired diff. (pp)", "Seeds ours lower"]
    out["hypothesis"] = (latex_table(
        "tab:hypothesis", "Hypothesis check: alert volume at 80\\% recall (AV@80\\%) of our system against periodic "
        "retraining, paired by seed. Paired difference = ours $-$ baseline in percentage points (mean $\\pm$ std over "
        "the seeds both have); negative favours our system. No significance test is claimed. Source: " + src + ".",
        hh, None, hyp_rows, "l" * (len(hh) - 4) + "cccc"),
        md_table("Hypothesis: alert volume at 80% recall, ours vs periodic retraining (paired by seed)", hh, hyp_rows))

    # the stream actually used: records and known fraud per experience (``full``, lowest seed present)
    sb_tex, sb_md = [], []
    for ds in DATASETS:
        d = per_exp[(per_exp["dataset"] == ds) & (per_exp["name"] == "full")] if not per_exp.empty else per_exp
        if d.empty:
            continue
        d = d[d["seed"] == d["seed"].min()].sort_values("experience")
        seed = int(d["seed"].iloc[0])
        for lab, c in (("records", "n"), ("known fraud", "n_fraud")):
            vals = [f"{int(v):,}" for v in d[c]]
            sb_tex.append([DS_LABEL[ds] if c == "n" else "", lab] + [v.replace(",", "{,}") for v in vals])
            sb_md.append([f"{DS_LABEL[ds]} (seed {seed})" if c == "n" else "", lab] + vals)
        if "steps" in d and d["steps"].notna().all():
            sb_tex.append(["", "time steps"] + list(d["steps"].astype(str).str.replace("-", "--")))
            sb_md.append(["", "time steps"] + list(d["steps"].astype(str)))
        sb_tex.append(["MIDRULE"])
    if sb_tex and sb_tex[-1] == ["MIDRULE"]:
        sb_tex.pop()
    eh = ["Dataset", ""] + [f"$E_{{{e}}}$" for e in range(1, 11)]
    out["stream"] = (latex_table(
        "tab:stream", "The stream used in every run (our system, lowest seed; city experiences vary slightly with the "
        "seed). $E_1$ excludes the canary hold-out. Known fraud: injected anomalies (cities) or illicit transactions "
        f"(Elliptic). Source: {src}.", eh, None, sb_tex, "ll" + "r" * 10).replace(
        r"\setlength{\tabcolsep}{3.5pt}", r"\setlength{\tabcolsep}{2.2pt}"),
        md_table("Stream: records and known fraud per experience", ["Dataset", ""] + [f"E{e}" for e in range(1, 11)],
                 sb_md))

    # ablations (seeds 0-2, full as the reference on the same seeds)
    agg_a = aggregate(runs, ABL_SEEDS)
    abody_tex, abody_md = [], []
    blocks = [("", "Reference", [("full", "our system, all modules")])] + list(ABLATIONS)
    for number, title, items in blocks:
        for latex, body in ((True, abody_tex), (False, abody_md)):
            if body:
                body.append(["MIDRULE"])
            for i, (n, lab) in enumerate(items):
                head = ((rf"{number}. {title}" if number else title) if i == 0 else "")
                row = [head, lab]
                for ds in DATASETS:
                    row += [cell(agg_a, ds, n, "auprc", latex), cell(agg_a, ds, n, "alert_volume", latex, 1, True)]
                body.append(row)
    ah = ["Ablation", "Setting"] + ["AUPRC", r"AV@80\%"] * 3
    out["ablations"] = (latex_table(
        "tab:ablations", "Ablations (seeds 0--2), AUPRC and alert volume at 80\\% recall (\\%), mean $\\pm$ std. Every setting is compared with the "
        "reference row (our system) on the same seeds. Elliptic is run only for ablation 1; "
        "``–'' marks settings that were not run. Ablation 2 (scoring function) is in \\texttt{results/tables/scoring.md}. "
        f"Source: {src}.", ah, ["", ""] + grp[1:], abody_tex, "ll" + "cc" * 3),
        md_table("Ablations (seeds 0-2): AUPRC and AV@80% (%)", ["Ablation", "Setting"] + [
            f"{DS_LABEL[d]} {m}" for d in DATASETS for m in ("AUPRC", "AV@80%")], abody_md))

    # ablation 2: scoring function
    sc = [pd.read_csv(f) for f in sorted(run_dir.glob("scoring_*_full_s*.csv"))]
    sc_runs = pd.DataFrame()
    if sc:
        s = pd.concat(sc, ignore_index=True)
        s = s[(s["n_fraud"] > 0) & s["seed"].isin(ABL_SEEDS)]
        sc_runs = s.groupby(["dataset", "scorer", "seed"])[["auprc", "recall_at_1pct", "alert_volume"]].mean().reset_index()
    sbody = {True: [], False: []}
    for latex in (True, False):
        for name, lab in SCORERS.items():
            row = [lab]
            for ds in DATASETS:
                r = sc_runs[(sc_runs["dataset"] == ds) & (sc_runs["scorer"] == name)] if len(sc_runs) else sc_runs
                if len(r):
                    row += [fmt(r["auprc"].mean(), r["auprc"].std(), 2, latex),
                            fmt(r["alert_volume"].mean(), r["alert_volume"].std(), 1, latex, True)]
                else:
                    row += ["–", "–"]
            sbody[latex].append(row)
    sh = ["Scorer"] + ["AUPRC", r"AV@80\%"] * 3
    out["scoring"] = (latex_table(
        "tab:scoring", "Ablation 2: scoring function, same model versions as our system (seeds 0--2), mean $\\pm$ std. "
        "Re-scored without training (\\texttt{scripts/run\\_scoring\\_ablation.py}); field surprisal reproduces the runs' "
        f"pre-feedback scores. Source: {src}.", sh, grp, sbody[True], "l" + "cc" * 3),
        md_table("Ablation 2: scoring function (AUPRC, AV@80% %)", ["Scorer"] + [
            f"{DS_LABEL[d]} {m}" for d in DATASETS for m in ("AUPRC", "AV@80%")], sbody[False]))

    for key, (tex, md) in out.items():
        (tables_dir / f"{key}.md").write_text(md, encoding="utf-8")
        if report_dir is not None:
            (report_dir / "tables").mkdir(parents=True, exist_ok=True)
            (report_dir / "tables" / f"{key}.tex").write_text(tex, encoding="utf-8")
    numbers = {"aggregate": agg.replace({np.nan: None}).to_dict("records"),
               "ablations": agg_a.replace({np.nan: None}).to_dict("records"),
               "hypothesis": hyp_num, "chance": chance or {},
               "scoring": sc_runs.replace({np.nan: None}).to_dict("records") if len(sc_runs) else []}
    (tables_dir / "numbers.json").write_text(json.dumps(numbers, indent=1, default=str), encoding="utf-8")
    if not per_exp.empty and "auprc" in per_exp:  # the values behind Figure auprc_per_experience
        pe = (per_exp[per_exp["name"].isin(list(METHODS))].groupby(["dataset", "name", "experience"])["auprc"]
              .mean().dropna().unstack("experience"))
        pe = pe[sorted(pe.columns, key=int)]
        exps = list(pe.columns)
        body = [[DS_LABEL.get(ds, ds), METHODS[n]] + [fmt(v, np.nan, 3, False) for v in r]
                for (ds, n), r in pe.reindex([(d, n) for d in DATASETS for n in METHODS]).dropna(how="all").iterrows()]
        (tables_dir / "per_experience.md").write_text(md_table(
            "AUPRC per experience (mean over seeds; the values of Figure auprc_per_experience)",
            ["Dataset", "Method"] + [f"E{e}" for e in exps], body), encoding="utf-8")
    if figures and report_dir is not None and not per_exp.empty:
        make_figures(per_exp, runs, report_dir / "figures")
    return numbers


# ---------------------------------------------------------------- figures
def make_figures(per_exp: pd.DataFrame, runs: pd.DataFrame, fig_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "pdf.fonttype": 42})
    fig_dir.mkdir(parents=True, exist_ok=True)
    color = {m: SERIES[i] for i, m in enumerate(FIG_METHODS)}  # fixed by method, never by rank
    cpath = ROOT / "results" / "tables" / "chance.json"
    chance = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else {}

    # Figure: AUPRC per experience, one panel per dataset
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 1.9), sharey=True)
    for ax, ds in zip(axes, DATASETS):
        d = per_exp[(per_exp["dataset"] == ds) & (per_exp["experience"] >= 2)]
        for m in FIG_METHODS:
            dm = d[d["name"] == m]
            if dm.empty or "auprc" not in dm:
                continue
            curve = dm.groupby("experience")["auprc"].mean().dropna()
            ax.plot(curve.index, curve.values, color=color[m], lw=1.2, marker="o", ms=2.5, label=METHODS[m])
        if ds in chance:  # chance-level AUPRC (random ranking), dashed reference line
            ax.axhline(chance[ds]["auprc"], color="#999999", lw=0.8, ls="--")
        ax.set_title(DS_LABEL[ds], fontsize=8)
        first = 2 if ds == "elliptic" else 5  # experiences with known fraud
        ax.set_xticks(range(first, 11, 1 if first == 5 else 2))
        ax.set_xlim(first - 0.4, 10.4)
        ax.set_xlabel("experience")
        ax.grid(axis="y", color="#e5e5e5", lw=0.5)
    axes[0].set_ylabel("AUPRC (mean over seeds)")
    fig.tight_layout()
    h, lab = axes[0].get_legend_handles_labels()
    if h:
        fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(fig_dir / "auprc_per_experience.pdf", bbox_inches="tight")
    plt.close(fig)

    # Figure: alert volume at 80% recall per method (dot + std bar), ours highlighted
    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.3), sharey=True)
    names = [n for n in METHODS if n in set(runs["name"])]
    for ax, ds in zip(axes, DATASETS):
        for i, n in enumerate(names):
            v = runs[(runs["dataset"] == ds) & (runs["name"] == n)]["alert_volume"].dropna() * 100
            if v.empty:
                continue
            c = SERIES[0] if n == "full" else "#666666"
            ax.errorbar(v.mean(), i, xerr=v.std() if len(v) > 1 else None, fmt="o", ms=3, color=c, lw=1, capsize=0)
        ax.axvline(80, color="#999999", lw=0.8, ls="--")  # random ranking
        ax.set_xscale("log")
        ax.set_xlim(0.1, 150)
        ax.set_xticks([0.1, 1, 10, 80], ["0.1", "1", "10", "80"])
        ax.set_title(DS_LABEL[ds], fontsize=8)
        ax.grid(axis="x", color="#e5e5e5", lw=0.5)
        ax.invert_yaxis() if ax is axes[0] else None
    axes[0].set_yticks(range(len(names)), [METHODS[n] for n in names], fontsize=6.5)
    fig.supxlabel("AV@80% (% of records, log scale; dashed: random ranking)", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "alert_volume.pdf", bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "final")
    ap.add_argument("--report-dir", type=Path, default=ROOT / "report")
    ap.add_argument("--tables-dir", type=Path, default=ROOT / "results" / "tables")
    ap.add_argument("--no-report", action="store_true", help="only results/tables (no .tex, no figures)")
    ap.add_argument("--chance", action="store_true", help="(re)compute results/tables/chance.json from the data")
    a = ap.parse_args(argv)
    cpath = ROOT / "results" / "tables" / "chance.json"
    if a.chance:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text(json.dumps(chance_levels(), indent=1), encoding="utf-8")
    chance = json.loads(cpath.read_text(encoding="utf-8")) if cpath.exists() else None
    n = build(a.run_dir.resolve(), None if a.no_report else a.report_dir, a.tables_dir, chance=chance)
    print(f"{len(n['aggregate'])} (dataset, method) cells, {len(n['ablations'])} ablation cells, "
          f"{len(n['scoring'])} scoring rows -> {a.tables_dir}" + ("" if a.no_report else f", {a.report_dir}/tables"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
