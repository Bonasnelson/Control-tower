"""Statistics of the clean confirmatory test, exactly as pre-registered in docs/design/clean_test_prereg.md §3-§4.

    python scripts/clean_test_stats.py            # results/clean_test/*.csv -> results/clean_test/stats.{md,json}

Unit of analysis: seed. Primary metric: AUPRC averaged over the experiences with known fraud (E5-E10).
Primary family (8 tests = 4 hypotheses x 2 cities), Holm-corrected, alpha = 0.05:
  H1a RO > R, H1b EO > E, H2 V2 non-inferior to P (margin 0.05), H3 V2 > EO.
Test: one-sided exact paired sign-flip permutation test on the mean seed difference (2^n sign patterns).
Also: 95% seed-bootstrap CI (10,000 resamples, fixed rng), d_z, seeds in favour. Secondary results are descriptive.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import GLOBAL_ANOMALY, LOCAL_ANOMALY, load_or_prepare  # noqa: E402

CITIES = ("philadelphia", "chicago")
ARMS = {"P": "t_periodic", "R": "t_replay", "RO": "t_replay_opt", "E": "t_ewc_replay", "EO": "t_ewc_replay_opt",
        "F": "t_full_ewc", "V2": "t_ours_v2", "FZ": "t_frozen", "CL": "t_chowliu"}
LABEL = {"P": "Periodic retraining", "R": "FT + replay", "RO": "FT + replay, O1", "E": "EWC + replay",
         "EO": "EWC + replay, O1", "F": "Week 4 system + EWC", "V2": "Ours v2 (proposed)", "FZ": "Frozen after E1",
         "CL": "Chow-Liu counts"}
HYPOTHESES = [("H1a", "RO", "R", 0.0), ("H1b", "EO", "E", 0.0), ("H2", "V2", "P", 0.05), ("H3", "V2", "EO", 0.0)]
SEEDS = tuple(range(10, 18))
ALPHA = 0.05


def sign_flip_p(d: np.ndarray) -> float:
    """One-sided exact p for mean(d) > 0 under random sign flips (ties count as extreme)."""
    obs = d.mean()
    flips = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    return float(((flips * d).mean(axis=1) >= obs - 1e-12).mean())


def bootstrap_ci(d: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = d[rng.integers(len(d), size=(n, len(d)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def holm(pvals: list[float]) -> list[float]:
    order = np.argsort(pvals)
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def run_metrics(run_dir: Path, city: str, arm: str, seed: int) -> dict | None:
    f = run_dir / f"{city}_{arm}_s{seed}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    ev = df[df["n_fraud"] > 0]
    train_min = df["train_seconds"].sum() / 60
    out = {"auprc": ev["auprc"].mean(), "alert_volume": ev["alert_volume"].mean() * 100,
           "recall_at_1pct": ev["recall_at_1pct"].mean(), "train_min": train_min,
           "train_min_no_e10": (df["train_seconds"].sum() - df.loc[df["experience"] == df["experience"].max(),
                                                                    "train_seconds"].sum()) / 60,
           "rollbacks": float((df.get("canary_decision") == "rolled_back").sum()),
           "labels_used": float(df["labels_used_total"].max()) if "labels_used_total" in df else 0.0,
           "ap_global": np.nan, "ap_local": np.nan}  # filled from the saved scores when they exist
    sc = run_dir / "scores" / f"{city}_{arm}_s{seed}.npz"
    if sc.exists():  # AP per anomaly type (each type against the normal records), averaged over experiences
        group = load_or_prepare(city, ROOT, seed=seed, label_free=True).group
        z = np.load(sc)
        ap = {"global": [], "local": []}
        for e in range(2, 11):
            if f"E{e}_idx" not in z.files:
                continue
            idx, s = z[f"E{e}_idx"], z[f"E{e}_score"]
            g = group[idx]
            for kind, code in (("global", GLOBAL_ANOMALY), ("local", LOCAL_ANOMALY)):
                keep = (g < 1000) | (g == code)
                if (g == code).any():
                    ap[kind].append(average_precision_score(g[keep] == code, s[keep]))
        out |= {f"ap_{k}": float(np.mean(v)) if v else np.nan for k, v in ap.items()}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "clean_test")
    a = ap.parse_args(argv)
    rows = []
    for city in CITIES:
        for code, arm in ARMS.items():
            for seed in SEEDS:
                m = run_metrics(a.run_dir, city, arm, seed)
                if m is not None:
                    rows.append({"city": city, "arm": code, "seed": seed, **m})
    runs = pd.DataFrame(rows)
    missing = [(c, k, s) for c in CITIES for k in ARMS for s in SEEDS
               if runs.empty or not ((runs.city == c) & (runs.arm == k) & (runs.seed == s)).any()]
    if missing:
        print(f"{len(missing)} runs missing, e.g. {missing[:3]}: the pre-registered test needs all of them")
        return 1

    tests = []
    for city in CITIES:
        piv = runs[runs.city == city].pivot(index="seed", columns="arm", values="auprc")
        for name, x, y, margin in HYPOTHESES:
            d = (piv[x] - piv[y]).to_numpy()
            lo, hi = bootstrap_ci(d)
            tests.append({"city": city, "hypothesis": name, "comparison": f"{x} vs {y}", "margin": margin,
                          "mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi,
                          "d_z": float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("inf"),
                          "seeds_in_favour": int((d + margin > 0).sum()), "n": int(len(d)),
                          "p": sign_flip_p(d + margin)})
    for t, padj in zip(tests, holm([t["p"] for t in tests])):
        t["p_holm"] = padj
        t["supported"] = bool(padj < ALPHA)
        if t["hypothesis"] == "H2":
            t["inferior"] = bool(t["ci_high"] < -t["margin"])

    metrics = ["auprc", "alert_volume", "recall_at_1pct", "ap_global", "ap_local", "train_min", "train_min_no_e10",
               "rollbacks", "labels_used"]
    summ = runs.groupby(["city", "arm"])[metrics].agg(["mean", "std"])
    lines = ["# Clean confirmatory test: results (pre-registered: docs/design/clean_test_prereg.md)", "",
             f"Seeds {SEEDS[0]}-{SEEDS[-1]} (n = {len(SEEDS)}), each with its own injected anomalies; label-free "
             "vocabulary cap. Primary metric: AUPRC over E5-E10.", "",
             "## Primary tests (one-sided exact sign-flip, Holm over 8 tests, alpha 0.05)", "",
             "| City | Hyp. | Comparison | Margin | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        sup = "yes" if t["supported"] else ("no (inferior)" if t.get("inferior") else "no")
        lines.append(f"| {t['city']} | {t['hypothesis']} | {t['comparison']} | {t['margin']:.2f} | "
                     f"{t['mean_diff']:+.3f} | [{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] | {t['d_z']:.2f} | "
                     f"{t['seeds_in_favour']}/{t['n']} | {t['p']:.4f} | {t['p_holm']:.4f} | {sup} |")
    lines += ["", "## Secondary (descriptive, mean ± std over seeds)", ""]
    for city in CITIES:
        lines += [f"### {city.title()}", "",
                  "| Arm | AUPRC | AV@80% | R@1% | AP global | AP local | Train min | Train min w/o E10 | Rollbacks | Labels |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for code in ARMS:
            r = summ.loc[(city, code)]
            cell = lambda m, d=3: f"{r[(m, 'mean')]:.{d}f} ± {r[(m, 'std')]:.{d}f}"
            lines.append(f"| {LABEL[code]} ({code}) | {cell('auprc')} | {cell('alert_volume', 2)} | "
                         f"{cell('recall_at_1pct', 2)} | {cell('ap_global')} | {cell('ap_local')} | "
                         f"{cell('train_min', 1)} | {cell('train_min_no_e10', 1)} | {cell('rollbacks', 1)} | "
                         f"{cell('labels_used', 0)} |")
        lines.append("")
    out = a.run_dir / "stats.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.run_dir / "stats.json").write_text(json.dumps({"tests": tests, "runs": runs.to_dict("records")}, indent=1,
                                                     default=float), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
