"""Test 3 (docs/design/test3_prereg.md, changelog #66): third detector and [UNK] input in the fusion.

    python scripts/test3_stats.py      # results/clean_test3 -> results/clean_test3/stats.{md,json}
    python scripts/test3_stats.py --run-dir results/clean_test2 --prefix t2 --seeds 20 21 22 23 24 25 26 27
        --out docs/research/explore25/test3_check.md   # check on the (seen) test-2 runs: must reproduce report 25

Run arms P, F, U (queue group T3, seeds 28-35). IF (Isolation Forest, label-free) is fitted here on E1..E_{e-1}.
Fused arms within each experience: FPF = Fisher(P, F), F3 = Fisher(P, F, IF), F4 = Fisher(P, F, U, IF), and the
secondary LW4 = learned weights over (P, F, U, IF) from the analyst's verdicts on past alerts.
Primary family (Holm over 4 tests, alpha 0.05, one-sided exact sign-flip over the 8 seeds):
  H8 F3 > FPF;  H9 F4 > F3   (x 2 cities).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import GLOBAL_ANOMALY, load_or_prepare  # noqa: E402
from controltower.fusion import LearnedWeights, fisher, spot_threshold  # noqa: E402
from controltower.stream_baselines import iforest_scores  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t2 = _load("test2_stats", "test2_stats.py")
cs = t2.cs

CITIES = ("philadelphia", "chicago")
SEEDS = tuple(range(28, 36))
RUNS = {"P": "periodic", "F": "full_ewc", "U": "full_ewc_unk"}
LABEL = {"P": "Periodic retraining", "F": "Week 4 system + EWC", "U": "F + [UNK] prior",
         "IF": "Isolation Forest (label-free)", "FPF": "Fisher(P, F) (test 2)", "F3": "Fisher(P, F, IF)",
         "F4": "Fisher(P, F, U, IF)", "LW4": "Learned weights (P, F, U, IF) †"}
HYPOTHESES = [("H8", "F3", "FPF"), ("H9", "F4", "F3")]
SPOT_ARMS = ("FPF", "F3", "F4")
BUDGET, Q, ALPHA = 0.01, 5e-3, 0.05


def scores_for_run(run_dir: Path, prefix: str, city: str, seed: int) -> dict | None:
    z = {}
    for code, arm in RUNS.items():
        f = run_dir / "scores" / f"{city}_{prefix}_{arm}_s{seed}.npz"
        if not f.exists():
            return None
        z[code] = np.load(f)
    data, exps = t2.experiences(city, seed)
    lw = LearnedWeights(4, budget=BUDGET)
    out = {}
    for e in range(2, len(exps) + 1):
        key = f"E{e}_idx"
        if key not in z["P"].files:
            continue
        idx = z["P"][key]
        for code in RUNS:
            assert np.array_equal(z[code][key], idx), (city, seed, code, e)
        assert np.array_equal(exps[e - 1], idx), (city, seed, e)  # rebuilt stream = run stream
        s = {code: z[code][f"E{e}_score"].astype(np.float64) for code in RUNS}
        s["IF"] = iforest_scores(data, np.concatenate(exps[:e - 1]), idx, seed=seed)
        s["FPF"] = fisher(s["P"], s["F"])
        s["F3"] = fisher(s["P"], s["F"], s["IF"])
        s["F4"] = fisher(s["P"], s["F"], s["U"], s["IF"])
        four = (s["P"], s["F"], s["U"], s["IF"])
        s["LW4"] = lw.score(*four)
        lw.review(data.group[idx] >= GLOBAL_ANOMALY, *four)  # the analyst's verdicts arrive after scoring
        out[e] = {"idx": idx, **s}
    return out


def spot_metrics(per_exp: dict, group: np.ndarray) -> dict[str, dict]:
    res: dict[str, dict] = {}
    for d in per_exp.values():
        y = group[d["idx"]] >= GLOBAL_ANOMALY
        if not y.any():
            continue
        for arm in SPOT_ARMS:
            s = d[arm]
            k = max(1, int(np.ceil(BUDGET * len(s))))
            top = np.zeros(len(s), bool)
            top[np.argsort(-s, kind="stable")[:k]] = True
            r = res.setdefault(arm, {})
            for name, a in (("top", top), ("spot", s > spot_threshold(s, q=Q))):
                r.setdefault(f"{name}_alerts", []).append(int(a.sum()))
                r.setdefault(f"{name}_recall", []).append(float(y[a].sum() / y.sum()))
                r.setdefault(f"{name}_precision", []).append(float(y[a].mean()) if a.any() else 0.0)
    return {arm: {k: float(np.mean(v)) for k, v in r.items()} for arm, r in res.items()}


def train_minutes(run_dir: Path, prefix: str, city: str, seed: int) -> dict[str, float]:
    m = {code: pd.read_csv(run_dir / f"{city}_{prefix}_{arm}_s{seed}.csv")["train_seconds"].sum() / 60
         for code, arm in RUNS.items()}
    m |= {"IF": 0.0, "FPF": m["P"] + m["F"], "F3": m["P"] + m["F"]}
    m["F4"] = m["LW4"] = m["P"] + m["F"] + m["U"]
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "clean_test3")
    ap.add_argument("--prefix", default="t3")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--out", type=Path, default=None, help="default: <run-dir>/stats.md (and .json)")
    a = ap.parse_args(argv)
    rows, spot_rows, missing = [], [], []
    for city in CITIES:
        for seed in a.seeds:
            per = scores_for_run(a.run_dir, a.prefix, city, seed)
            if per is None:
                missing.append((city, seed))
                continue
            group = load_or_prepare(city, ROOT, seed=seed, label_free=True).group
            mins = train_minutes(a.run_dir, a.prefix, city, seed)
            for arm, m in t2.run_metrics(per, group).items():
                rows.append({"city": city, "seed": seed, "arm": arm, **m, "train_min": mins[arm]})
            for arm, m in spot_metrics(per, group).items():
                spot_rows.append({"city": city, "seed": seed, "arm": arm, **m})
    if missing:
        print(f"{len(missing)} city/seed pairs incomplete, e.g. {missing[:3]}: the pre-registered test needs all")
        return 1
    runs, spots = pd.DataFrame(rows), pd.DataFrame(spot_rows)
    tests = []
    for city in CITIES:
        piv = runs[runs.city == city].pivot(index="seed", columns="arm", values="auprc")
        for name, x, y in HYPOTHESES:
            d = (piv[x] - piv[y]).to_numpy()
            lo, hi = cs.bootstrap_ci(d)
            sd = d.std(ddof=1)
            tests.append({"city": city, "hypothesis": name, "comparison": f"{x} vs {y}", "mean_diff": float(d.mean()),
                          "ci_low": lo, "ci_high": hi, "d_z": float(d.mean() / sd) if sd > 0 else float("inf"),
                          "seeds_in_favour": int((d > 0).sum()), "n": len(d), "p": cs.sign_flip_p(d)})
    for t, padj in zip(tests, cs.holm([t["p"] for t in tests])):
        t["p_holm"], t["supported"] = padj, bool(padj < ALPHA)
    seeds = sorted(a.seeds)
    lines = [f"# Test 3: results (pre-registered: docs/design/test3_prereg.md; run dir {a.run_dir.name})", "",
             f"Seeds {seeds[0]}-{seeds[-1]} (n = {len(seeds)}), fresh anomalies per seed, label-free vocabulary cap. "
             "Primary metric: AUPRC over the experiences with known fraud, computed from the saved scores.", "",
             f"## Primary tests (one-sided exact sign-flip, Holm over {len(tests)} tests, alpha 0.05)", "",
             "| City | Hyp. | Comparison | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['city']} | {t['hypothesis']} | {t['comparison']} | {t['mean_diff']:+.3f} | "
                     f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] | {t['d_z']:.2f} | {t['seeds_in_favour']}/{t['n']} | "
                     f"{t['p']:.4f} | {t['p_holm']:.4f} | {'yes' if t['supported'] else 'no'} |")
    lines += ["", "## Secondary (descriptive, mean ± std over seeds)", "",
              "IF's gain acts through the global anomalies, whose injection (never-seen values, amounts 2-5x the "
              "99.9% quantile) is what a frequency-feature forest isolates; see AP global vs AP local. "
              "† uses the simulated analyst's verdicts on past alerts.", ""]
    summ = runs.groupby(["city", "arm"]).agg(["mean", "std"])
    for city in CITIES:
        lines += [f"### {city.title()}", "", "| Arm | AUPRC | AV@80% | AP global | AP local | Train min |",
                  "|---|---|---|---|---|---|"]
        for code in LABEL:
            r = summ.loc[(city, code)]
            c = lambda m, k=3: f"{r[(m, 'mean')]:.{k}f} ± {r[(m, 'std')]:.{k}f}"
            lines.append(f"| {LABEL[code]} ({code}) | {c('auprc')} | {c('alert_volume', 2)} | {c('ap_global')} | "
                         f"{c('ap_local')} | {c('train_min', 1)} |")
        lines += ["", f"Alert threshold, mean per experience with fraud (top 1 % vs SPOT q = {Q}):", "",
                  "| Arm | Top-1% alerts | recall | precision | SPOT alerts | recall | precision |",
                  "|---|---|---|---|---|---|---|"]
        sm = spots[spots.city == city].groupby("arm").mean(numeric_only=True)
        for code in SPOT_ARMS:
            r = sm.loc[code]
            lines.append(f"| {code} | {r.top_alerts:.1f} | {r.top_recall:.3f} | {r.top_precision:.3f} | "
                         f"{r.spot_alerts:.1f} | {r.spot_recall:.3f} | {r.spot_precision:.3f} |")
        lines.append("")
    out = a.out or a.run_dir / "stats.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"tests": tests, "runs": runs.to_dict("records"),
                                                    "spot": spots.to_dict("records")}, indent=1, default=float),
                                        encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
