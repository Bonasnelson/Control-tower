"""Test 4 pilot (docs/design/test4_pilot_prereg.md, changelog #77): design data only, never evidence.

    python scripts/test4_pilot_stats.py            # -> results/test4_pilot/pilot.{md,json}

On the already-opened test-2 seeds 20-27 it compares the final detector F4 = Fisher(P, F, U, IF) with the matched
control C4 = Fisher(P, P', P_U, IF), which has no continual model. P, P', F, U come from the saved test-2 scores,
P_U from the pilot runs (queue group PU), IF is fitted here as in scripts/test3_stats.py.
Per seed d_i = log(AV80_F4 / AV80_C4); effect d_z = -mean(d)/sd(d), shrunk by Hedges' factor; d* = the smaller of
the two cities. The pre-registered rule maps d* to the number of fresh test-4 seeds (see RULE).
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

CITIES = ("philadelphia", "chicago")
SEEDS = tuple(range(20, 28))
T2_DIR, PILOT_DIR = ROOT / "results" / "clean_test2", ROOT / "results" / "test4_pilot"
T2_RUNS = {"P": "t2_periodic", "Pb": "t2_periodic_b", "F": "t2_full_ewc", "U": "t2_full_ewc_unk"}
PU_RUN = "t4p_periodic_unk"
# pre-registered rule (docs/design/test4_pilot_prereg.md); thresholds on the shrunk effect d*
RULE = [(0.85, 16, "H11 confirmatory"), (0.30, 24, "H11 confirmatory"),
        (-np.inf, 16, "H11 declared underpowered / likely null before unblinding")]


def hedges(n: int) -> float:
    return 1 - 3 / (4 * (n - 1) - 1)


def decide(d_star: float) -> tuple[int, str]:
    for threshold, n, status in RULE:
        if d_star >= threshold:
            return n, status
    raise AssertionError("unreachable")


def scores_for_seed(city: str, seed: int, pu_from: str | None = None) -> dict | None:
    z = {}
    for code, run in T2_RUNS.items():
        f = T2_DIR / "scores" / f"{city}_{run}_s{seed}.npz"
        if not f.exists():
            return None
        z[code] = np.load(f)
    if pu_from is None:
        f = PILOT_DIR / "scores" / f"{city}_{PU_RUN}_s{seed}.npz"
        if not f.exists():
            return None
        z["PU"] = np.load(f)
    else:  # code check only: stand in another saved arm for P_U
        z["PU"] = z[pu_from]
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
        s["C3"] = fisher(s["P"], s["Pb"], s["IF"])  # weaker control, descriptive
        out[e] = {"idx": idx, **s}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=list(SEEDS))
    ap.add_argument("--pu-from", choices=list(T2_RUNS), default=None,
                    help="code check only: use a saved test-2 arm in place of P_U; prints no decision")
    a = ap.parse_args(argv)
    rows, missing = [], []
    for city in CITIES:
        group = None
        for seed in a.seeds:
            per = scores_for_seed(city, seed, a.pu_from)
            if per is None:
                missing.append((city, seed))
                continue
            group = load_or_prepare(city, ROOT, seed=seed, label_free=True).group
            for arm, m in t2.run_metrics(per, group).items():
                rows.append({"city": city, "seed": seed, "arm": arm, **m})
    if missing:
        print(f"{len(missing)} city/seed pairs incomplete, e.g. {missing[:3]}: the pilot needs all 16")
        return 1
    if a.pu_from is not None:
        print(f"code check passed on {len(rows)} arm rows (P_U replaced by {a.pu_from}); no decision computed")
        return 0
    runs = pd.DataFrame(rows)
    res = {}
    for city in CITIES:
        av = runs[runs.city == city].pivot(index="seed", columns="arm", values="alert_volume")
        d = np.log(av["F4"] / av["C4"]).to_numpy()
        sd = d.std(ddof=1)
        dz = float(-d.mean() / sd) if sd > 0 else float("inf")
        res[city] = {"n": len(d), "mean_log_ratio": float(d.mean()), "geo_ratio": float(np.exp(d.mean())),
                     "d_z": dz, "d_z_shrunk": dz * hedges(len(d)), "seeds_F4_better": int((d < 0).sum())}
    d_star = min(r["d_z_shrunk"] for r in res.values())
    n, status = decide(d_star)
    means = runs.groupby(["city", "arm"])[["auprc", "alert_volume", "ap_global", "ap_local"]].mean()
    out = {"design_data_only": True, "seeds": list(a.seeds), "per_city": res, "d_star": d_star,
           "test4_seeds": n, "h11_status": status, "arm_means": means.reset_index().to_dict(orient="records")}
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    (PILOT_DIR / "pilot.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    lines = ["# Test 4 pilot: design data only (pre-registered: docs/design/test4_pilot_prereg.md)", "",
             f"Seeds {a.seeds[0]}-{a.seeds[-1]} (opened in test 2). d_i = log(AV80_F4 / AV80_C4), "
             "C4 = Fisher(P, P', P_U, IF).", "",
             "| City | geo. ratio F4/C4 | d_z | d_z shrunk | seeds F4 better |", "|---|---|---|---|---|"]
    lines += [f"| {c} | {r['geo_ratio']:.3f} | {r['d_z']:.2f} | {r['d_z_shrunk']:.2f} | {r['seeds_F4_better']}/{r['n']} |"
              for c, r in res.items()]
    lines += ["", f"**d\\* = {d_star:.2f} → test 4 uses {n} fresh seeds; {status}.**", "",
              "Arm means (descriptive):", "", "| City | Arm | AUPRC | AV@80 (%) | AP global | AP local |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {c} | {arm} | {m.auprc:.3f} | {m.alert_volume:.2f} | {m.ap_global:.2f} | {m.ap_local:.2f} |"
              for (c, arm), m in means.iterrows()]
    (PILOT_DIR / "pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")  # the Windows console is cp1252
    print("\n".join(lines[:8 + len(res)]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
