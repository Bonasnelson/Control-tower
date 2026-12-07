"""Test 2 (docs/design/test2_prereg.md, changelog #63): fused scores and pre-registered statistics.

    python scripts/test2_stats.py      # results/clean_test2 -> results/clean_test2/stats.{md,json}

Run arms (queue group T2, seeds 20-27): P periodic retraining, Pb the same with another model seed (control),
F Week 4 system + EWC, U = F + [UNK] rare-value prior. Fused arms are built here from the saved per-record
scores, within each experience (src/controltower/fusion.py). Every metric is computed from the scores, the same
way for run and fused arms: AUPRC averaged over the experiences with known fraud.
Primary family (Holm over 8 tests, alpha 0.05, one-sided exact sign-flip over the 8 seeds):
  H4 Fisher(P,F) > P;  H5 Fisher(P,F) > F;  H6 Fisher(P,F) > Fisher(P,Pb);  H7 U > F   (x 2 cities).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import GLOBAL_ANOMALY, LOCAL_ANOMALY, build_experiences, load_or_prepare, load_yaml  # noqa: E402
from controltower.fusion import CountScorer, fisher, minp  # noqa: E402
from controltower.governance import build_canary  # noqa: E402
from controltower.stream_baselines import alert_volume, discrete_fields  # noqa: E402

_spec = importlib.util.spec_from_file_location("clean_test_stats", ROOT / "scripts" / "clean_test_stats.py")
cs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cs)

CITIES = ("philadelphia", "chicago")
SEEDS = tuple(range(20, 28))
RUN_ARMS = {"P": "t2_periodic", "Pb": "t2_periodic_b", "F": "t2_full_ewc", "U": "t2_full_ewc_unk"}
LABEL = {"P": "Periodic retraining", "Pb": "Periodic retraining, other model seed", "F": "Week 4 system + EWC",
         "U": "F + [UNK] prior", "FPF": "Fisher(P, F)", "FPPb": "Fisher(P, Pb) (control)", "FPU": "Fisher(P, U)",
         "MPF": "min-p(Fisher(P,F), tail, OE) *", "MP": "min-p(P, tail, OE) *", "MC": "min-p(tail, OE), counts only *"}
FUSED = {"FPF": ("P", "F"), "FPPb": ("P", "Pb"), "FPU": ("P", "U")}
HYPOTHESES = [("H4", "FPF", "P"), ("H5", "FPF", "F"), ("H6", "FPF", "FPPb"), ("H7", "U", "F")]
ALPHA = 0.05


def experiences(city: str, seed: int) -> tuple:
    """The stream exactly as scripts/run_pipeline.py builds it for the clean-test data flags."""
    pcfg = load_yaml(ROOT / "configs" / "pipeline.yaml")
    data = load_or_prepare(city, ROOT, seed=seed, label_free=True)
    exps = build_experiences(data, load_yaml(ROOT / "configs" / "scenarios" / f"{pcfg['city_scenario']}.yaml"),
                             np.random.default_rng(seed))
    labels = (data.group >= 1000).astype(np.int64)
    _, _, exps, _ = build_canary(exps, labels, pcfg["canary"]["n_good"], pcfg["canary"]["max_bad"],
                                 np.random.default_rng(seed))
    return data, exps


def scores_for_run(run_dir: Path, city: str, seed: int) -> dict[int, dict[str, np.ndarray]] | None:
    """{experience: {arm: scores}} with run, fused and count-fused arms; None if a run file is missing."""
    z = {}
    for code, arm in RUN_ARMS.items():
        f = run_dir / "scores" / f"{city}_{arm}_s{seed}.npz"
        if not f.exists():
            return None
        z[code] = np.load(f)
    data, exps = experiences(city, seed)
    codes, cards = discrete_fields(data, exps[0])
    out = {}
    for e in range(2, len(exps) + 1):
        key = f"E{e}_idx"
        if key not in z["P"].files:
            continue
        idx = z["P"][key]
        for code in RUN_ARMS:
            assert np.array_equal(z[code][key], idx), (city, seed, code, e)
        assert np.array_equal(exps[e - 1], idx), (city, seed, e)  # rebuilt stream = run stream
        s = {code: z[code][f"E{e}_score"].astype(np.float64) for code in RUN_ARMS}
        for name, (a, b) in FUSED.items():
            s[name] = fisher(s[a], s[b])
        cnt = CountScorer(codes, cards, data.num[:, 0], np.concatenate(exps[:e - 1]))
        tail, oe = cnt.tail(idx), cnt.oe_max(idx)
        s["MPF"], s["MP"], s["MC"] = minp(s["FPF"], tail, oe), minp(s["P"], tail, oe), minp(tail, oe)
        out[e] = {"idx": idx, **s}
    return out


def run_metrics(per_exp: dict, group: np.ndarray) -> dict[str, dict]:
    res: dict[str, dict] = {}
    for e, d in per_exp.items():
        g = group[d["idx"]]
        y = g >= GLOBAL_ANOMALY
        if not y.any():
            continue
        for arm, s in d.items():
            if arm == "idx":
                continue
            r = res.setdefault(arm, {"auprc": [], "alert_volume": [], "ap_global": [], "ap_local": []})
            r["auprc"].append(average_precision_score(y, s))
            r["alert_volume"].append(100 * alert_volume(s, y.astype(int), 0.8))
            for kind, code in (("global", GLOBAL_ANOMALY), ("local", LOCAL_ANOMALY)):
                keep = (g < GLOBAL_ANOMALY) | (g == code)
                if (g == code).any():
                    r[f"ap_{kind}"].append(average_precision_score(g[keep] == code, s[keep]))
    return {arm: {k: float(np.mean(v)) if v else np.nan for k, v in r.items()} for arm, r in res.items()}


def train_minutes(run_dir: Path, city: str, seed: int) -> dict[str, float]:
    m = {code: pd.read_csv(run_dir / f"{city}_{arm}_s{seed}.csv")["train_seconds"].sum() / 60
         for code, arm in RUN_ARMS.items()}
    for name, (a, b) in FUSED.items():
        m[name] = m[a] + m[b]
    m["MPF"], m["MP"], m["MC"] = m["FPF"], m["P"], 0.0
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "clean_test2")
    a = ap.parse_args(argv)
    rows, missing = [], []
    for city in CITIES:
        for seed in SEEDS:
            per = scores_for_run(a.run_dir, city, seed)
            if per is None:
                missing.append((city, seed))
                continue
            group = load_or_prepare(city, ROOT, seed=seed, label_free=True).group
            mins = train_minutes(a.run_dir, city, seed)
            for arm, m in run_metrics(per, group).items():
                rows.append({"city": city, "seed": seed, "arm": arm, **m, "train_min": mins[arm]})
    if missing:
        print(f"{len(missing)} city/seed pairs incomplete, e.g. {missing[:3]}: the pre-registered test needs all")
        return 1
    runs = pd.DataFrame(rows)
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
    lines = ["# Test 2: results (pre-registered: docs/design/test2_prereg.md)", "",
             f"Seeds {SEEDS[0]}-{SEEDS[-1]} (n = {len(SEEDS)}), fresh anomalies per seed, label-free vocabulary cap. "
             "Primary metric: AUPRC over the experiences with known fraud, computed from the saved scores.", "",
             "## Primary tests (one-sided exact sign-flip, Holm over 8 tests, alpha 0.05)", "",
             "| City | Hyp. | Comparison | Mean diff. | 95% CI | d_z | Seeds in favour | p | p (Holm) | Supported |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['city']} | {t['hypothesis']} | {t['comparison']} | {t['mean_diff']:+.3f} | "
                     f"[{t['ci_low']:+.3f}, {t['ci_high']:+.3f}] | {t['d_z']:.2f} | {t['seeds_in_favour']}/{t['n']} | "
                     f"{t['p']:.4f} | {t['p_holm']:.4f} | {'yes' if t['supported'] else 'no'} |")
    lines += ["", "## Secondary (descriptive, mean ± std over seeds)", "",
              "\\* uses the count scores `tail` and `oe_max`, which match how the anomalies are injected: "
              "secondary analysis only, not evidence for real fraud.", ""]
    summ = runs.groupby(["city", "arm"]).agg(["mean", "std"])
    for city in CITIES:
        lines += [f"### {city.title()}", "", "| Arm | AUPRC | AV@80% | AP global | AP local | Train min |",
                  "|---|---|---|---|---|---|"]
        for code in LABEL:
            r = summ.loc[(city, code)]
            c = lambda m, k=3: f"{r[(m, 'mean')]:.{k}f} ± {r[(m, 'std')]:.{k}f}"
            lines.append(f"| {LABEL[code]} ({code}) | {c('auprc')} | {c('alert_volume', 2)} | {c('ap_global')} | "
                         f"{c('ap_local')} | {c('train_min', 1)} |")
        lines.append("")
    (a.run_dir / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.run_dir / "stats.json").write_text(json.dumps({"tests": tests, "runs": runs.to_dict("records")}, indent=1,
                                                     default=float), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
