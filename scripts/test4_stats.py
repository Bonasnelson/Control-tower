"""Test 4, small (docs/design/test4_prereg.md, changelog #79): alert volume of the final detector.

    python scripts/test4_stats.py      # results/clean_test4 -> results/clean_test4/stats.{md,json}
    python scripts/test4_stats.py --run-dir results/clean_test2 --prefix t2 --pu-dir results/test4_pilot \
        --pu-prefix t4p --seeds 20 21 22 23 24 25 26 27 --out docs/research/explore25/test4_check.md
        # code check on the (seen) test-2 + pilot runs: must reproduce the pilot (F4/C4 0.969 Phil., 0.700 Chic.)

Run arms P, P', F, U, P_U (queue group T4, seeds 36-39). IF is fitted here on E1..E_{e-1} as in test 3.
Fused arms within each experience: F4 = Fisher(P, F, U, IF) (the final detector), C4 = Fisher(P, P', P_U, IF)
(matched control without a continual model), C3 = Fisher(P, P', IF) (descriptive).
Unit = one (city, seed) pair: 2 cities x 4 seeds = 8 units, one-sided exact sign-flip (256 patterns), Holm over 2:
  H10  mean log(AV_F4 / AV_P)  < log 0.8   (F4 needs at least 20% fewer alerts than periodic retraining)
  H11  mean log(AV_F4 / AV_C4) < 0         (F4 needs fewer alerts than the matched control)
AV = AV@80, the share of records alerted to catch 80% of the known fraud, averaged over experiences with fraud.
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
from controltower.data.payments import load_or_prepare  # noqa: E402
from controltower.fusion import fisher  # noqa: E402
from controltower.stream_baselines import iforest_scores  # noqa: E402


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


t2 = _load("test2_stats", "test2_stats.py")
cs = t2.cs

CITIES = ("philadelphia", "chicago")
SEEDS = tuple(range(36, 40))
RUNS = {"P": "periodic", "Pb": "periodic_b", "F": "full_ewc", "U": "full_ewc_unk", "PU": "periodic_unk"}
LABEL = {"P": "Periodic retraining", "Pb": "Periodic retraining, model seed + 1000 (P')",
         "F": "Week 4 system + EWC", "U": "F + [UNK] prior", "PU": "Periodic retraining + [UNK] prior (P_U)",
         "IF": "Isolation Forest (label-free)", "F4": "Fisher(P, F, U, IF): final detector",
         "C4": "Fisher(P, P', P_U, IF): matched control", "C3": "Fisher(P, P', IF)"}
# (name, arm, reference, margin): d_i = log(margin) - log(AV_arm / AV_ref); supported if mean(d) > 0 after Holm
HYPOTHESES = [("H10", "F4", "P", 0.8), ("H11", "F4", "C4", 1.0)]
ALPHA = 0.05


def scores_for_run(files: dict[str, Path], city: str, seed: int) -> dict | None:
    z = {}
    for code, f in files.items():
        if not f.exists():
            return None
        z[code] = np.load(f)
    data, exps = t2.experiences(city, seed)
    out = {}
    for e in range(2, len(exps) + 1):
        key = f"E{e}_idx"
        if key not in z["P"].files:
            continue
        idx = z["P"][key]
        for code in z:
            assert np.array_equal(z[code][key], idx), (city, seed, code, e)
        assert np.array_equal(exps[e - 1], idx), (city, seed, e)  # rebuilt stream = run stream
        s = {code: z[code][f"E{e}_score"].astype(np.float64) for code in z}
        s["IF"] = iforest_scores(data, np.concatenate(exps[:e - 1]), idx, seed=seed)
        s["F4"] = fisher(s["P"], s["F"], s["U"], s["IF"])
        s["C4"] = fisher(s["P"], s["Pb"], s["PU"], s["IF"])
        s["C3"] = fisher(s["P"], s["Pb"], s["IF"])
        out[e] = {"idx": idx, **s}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=ROOT / "results" / "clean_test4")
    ap.add_argument("--prefix", default="t4")
    ap.add_argument("--pu-dir", type=Path, default=None, help="default: --run-dir")
    ap.add_argument("--pu-prefix", default=None, help="default: --prefix")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--out", type=Path, default=None, help="default: <run-dir>/stats.md (and .json)")
    a = ap.parse_args(argv)
    pu_dir, pu_prefix = a.pu_dir or a.run_dir, a.pu_prefix or a.prefix
    rows, missing = [], []
    for city in CITIES:
        for seed in a.seeds:
            files = {code: a.run_dir / "scores" / f"{city}_{a.prefix}_{arm}_s{seed}.npz"
                     for code, arm in RUNS.items() if code != "PU"}
            files["PU"] = pu_dir / "scores" / f"{city}_{pu_prefix}_{RUNS['PU']}_s{seed}.npz"
            per = scores_for_run(files, city, seed)
            if per is None:
                missing.append((city, seed))
                continue
            group = load_or_prepare(city, ROOT, seed=seed, label_free=True).group
            for arm, m in t2.run_metrics(per, group).items():
                rows.append({"city": city, "seed": seed, "arm": arm, **m})
    if missing:
        print(f"{len(missing)} city/seed pairs incomplete, e.g. {missing[:3]}: the pre-registered test needs all")
        return 1
    runs = pd.DataFrame(rows)
    av = runs.pivot(index=["city", "seed"], columns="arm", values="alert_volume")
    tests, per_city = [], []
    for name, x, y, margin in HYPOTHESES:
        lr = np.log(av[x] / av[y])  # log ratio per unit (city, seed)
        d = (np.log(margin) - lr).to_numpy()
        lo, hi = cs.bootstrap_ci(lr.to_numpy())
        sd = d.std(ddof=1)
        tests.append({"hypothesis": name, "comparison": f"AV {x} / AV {y} < {margin}", "n": len(d),
                      "geo_ratio": float(np.exp(lr.mean())), "ratio_ci_low": float(np.exp(lo)),
                      "ratio_ci_high": float(np.exp(hi)), "d_z": float(d.mean() / sd) if sd > 0 else float("inf"),
                      "units_in_favour": int((d > 0).sum()), "p": cs.sign_flip_p(d)})
        for city in CITIES:
            c = lr.loc[city]
            per_city.append({"hypothesis": name, "city": city, "geo_ratio": float(np.exp(c.mean())),
                             "seeds_in_favour": int((np.log(margin) - c > 0).sum()), "n": len(c)})
    for t, padj in zip(tests, cs.holm([t["p"] for t in tests])):
        t["p_holm"], t["supported"] = padj, bool(padj < ALPHA)
    seeds = sorted(a.seeds)
    lines = [f"# Test 4 (small): results (pre-registered: docs/design/test4_prereg.md; run dir {a.run_dir.name})", "",
             f"Seeds {seeds[0]}-{seeds[-1]} x 2 cities = {len(seeds) * 2} units, fresh anomalies per seed, "
             "label-free vocabulary cap. Metric: AV@80 (% of records alerted to catch 80% of the known fraud), "
             "mean over the experiences with fraud.", "",
             f"## Primary tests (one-sided exact sign-flip on log ratios, Holm over {len(tests)} tests, alpha 0.05)",
             "", "| Hyp. | Claim | Geo. mean ratio | 95% CI | d_z | Units in favour | p | p (Holm) | Supported |",
             "|---|---|---|---|---|---|---|---|---|"]
    for t in tests:
        lines.append(f"| {t['hypothesis']} | {t['comparison']} | {t['geo_ratio']:.3f} | "
                     f"[{t['ratio_ci_low']:.3f}, {t['ratio_ci_high']:.3f}] | {t['d_z']:.2f} | "
                     f"{t['units_in_favour']}/{t['n']} | {t['p']:.4f} | {t['p_holm']:.4f} | "
                     f"{'yes' if t['supported'] else 'no'} |")
    lines += ["", "## Per city (descriptive; not tested separately)", "",
              "| Hyp. | City | Geo. mean ratio | Seeds in favour |", "|---|---|---|---|"]
    lines += [f"| {r['hypothesis']} | {r['city']} | {r['geo_ratio']:.3f} | {r['seeds_in_favour']}/{r['n']} |"
              for r in per_city]
    lines += ["", "## Arms (descriptive, mean ± std over seeds)", ""]
    summ = runs.groupby(["city", "arm"]).agg(["mean", "std"])
    for city in CITIES:
        lines += [f"### {city.title()}", "", "| Arm | AUPRC | AV@80 (%) | AP global | AP local |", "|---|---|---|---|---|"]
        for code in LABEL:
            r = summ.loc[(city, code)]
            c = lambda m, k=3: f"{r[(m, 'mean')]:.{k}f} ± {r[(m, 'std')]:.{k}f}"
            lines.append(f"| {LABEL[code]} ({code}) | {c('auprc')} | {c('alert_volume', 2)} | {c('ap_global')} | "
                         f"{c('ap_local')} |")
        lines.append("")
    out = a.out or a.run_dir / "stats.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"tests": tests, "per_city": per_city,
                                                    "runs": runs.to_dict("records")}, indent=1, default=float),
                                        encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console is cp1252
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
