"""Check the numbers written in report/main.tex against the result files (Week 5, W5-9).

    python scripts/check_report_numbers.py          # exit 1 if any claim does not match

Each claim below is a phrase of the report with its numbers left as fields. The script fills the fields from the
result files (the tests' stats.json, the run CSVs, results/tables/numbers.json), formats them as the report does,
and checks that the phrase occurs in main.tex (whitespace ignored). A failing claim prints the phrase it expected.
The generated tables (report/tables/*.tex) are not checked here: they are written from the same files by
scripts/make_tables.py and scripts/make_test_tables.py.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CITIES = ("philadelphia", "chicago")


def load_test(folder: str) -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    d = json.loads((ROOT / "results" / folder / "stats.json").read_text(encoding="utf-8"))
    return pd.DataFrame(d["runs"]), d["tests"], pd.DataFrame(d.get("spot", []))


T1, T1H, _ = load_test("clean_test")
T2, T2H, _ = load_test("clean_test2")
T3, T3H, SPOT = load_test("clean_test3")
T4 = json.loads((ROOT / "results" / "clean_test4" / "stats.json").read_text(encoding="utf-8"))
NUM = json.loads((ROOT / "results" / "tables" / "numbers.json").read_text(encoding="utf-8"))
DEV = pd.DataFrame(NUM["aggregate"])
ABL = pd.DataFrame(NUM["ablations"])
SCO = pd.DataFrame(NUM["scoring"])


def m(runs: pd.DataFrame, arm: str, city: str, col: str = "auprc") -> float:
    return float(runs[(runs.arm == arm) & (runs.city == city)][col].mean())


def per_seed(runs: pd.DataFrame, city: str, col: str = "auprc") -> pd.DataFrame:
    return runs[runs.city == city].pivot(index="seed", columns="arm", values=col)


def hyp(tests: list[dict], h: str, city: str) -> dict:
    return next(t for t in tests if t["hypothesis"] == h and t["city"] == city)


def dev(name: str, ds: str, col: str = "auprc_mean") -> float:
    return float(DEV[(DEV.name == name) & (DEV.dataset == ds)][col].iloc[0])


def abl(name: str, ds: str, col: str = "auprc_mean") -> float:
    return float(ABL[(ABL.name == name) & (ABL.dataset == ds)][col].iloc[0])


def sco(scorer: str, ds: str) -> float:
    return float(SCO[(SCO.scorer == scorer) & (SCO.dataset == ds)].auprc.mean())


def spot(arm: str, city: str, col: str) -> float:
    return float(SPOT[(SPOT.arm == arm) & (SPOT.city == city)][col].mean())


def t3_minutes(no_e10: bool) -> dict[str, dict[str, float]]:
    """Mean training minutes per run of the test-3 run arms, with or without the training after E10."""
    out: dict[str, dict[str, float]] = {}
    for city in CITIES:
        for code, arm in (("P", "periodic"), ("F", "full_ewc"), ("U", "full_ewc_unk")):
            vals = []
            for f in sorted((ROOT / "results" / "clean_test3").glob(f"{city}_t3_{arm}_s*.csv")):
                r = pd.read_csv(f)
                if no_e10:
                    r = r[r.experience < 10]
                vals.append(r.train_seconds.sum() / 60)
            out.setdefault(city, {})[code] = float(np.mean(vals))
        o = out[city]
        o["F4"] = o["P"] + o["F"] + o["U"]
    return out


def dev_raw_final(city: str, name: str) -> tuple[float, float]:
    """AUPRC before (raw) and after the feedback re-rank, development runs, mean over seeds of E5-E10."""
    raw, fin = [], []
    for f in sorted((ROOT / "results" / "final").glob(f"{city}_{name}_s[0-9].csv")):
        r = pd.read_csv(f)
        r = r[r.experience >= 5]
        raw.append(r.raw_auprc.mean())
        fin.append(r.auprc.mean())
    return float(np.mean(raw)), float(np.mean(fin))


def reproduction() -> dict[str, tuple[float, float]]:
    out = {}
    for line in (ROOT / "results" / "summary_philadelphia_baseline_ae.md").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) > 3 and c[0] in ("SEL", "JEL") and c[0] not in out:
            mean, std = (float(x) for x in c[3].split("±"))
            out[c[0]] = (mean, std)
    return out


def pct(x: float) -> str:
    return f"{100 * x:.2f}"


def claims() -> list[tuple[str, str]]:
    """(where, phrase) pairs; phrases are LaTeX as written in main.tex."""
    ph, ch = "philadelphia", "chicago"
    c: list[tuple[str, str]] = []
    # ---- test 3 headline (abstract, introduction, results, conclusion)
    f4 = {k: m(T3, "F4", k) for k in CITIES}
    p3 = {k: m(T3, "P", k) for k in CITIES}
    av_f4 = {k: m(T3, "F4", k, "alert_volume") / 100 for k in CITIES}
    av_p = {k: m(T3, "P", k, "alert_volume") / 100 for k in CITIES}
    c.append(("results", f"(Figure~\\ref{{fig:fusion}}): it has the highest AUPRC of the equal-weight arms on "
                         f"both cities ({f4[ph]:.3f} and {f4[ch]:.3f})"))
    c.append(("results", f"it alerts {pct(av_f4[ph])}\\% and {pct(av_f4[ch])}\\% of the records, against "
                         f"{pct(av_p[ph])}\\% and {pct(av_p[ch])}\\% for periodic retraining"))
    mins, mins10 = t3_minutes(False), t3_minutes(True)
    ratios = [mins[k]["F4"] / mins[k]["P"] for k in CITIES] + [mins10[k]["F4"] / mins10[k]["P"] for k in CITIES]
    rr = f"{min(ratios):.1f} to {max(ratios):.1f} times"
    c.append(("abstract", f"at {rr} the training cost of periodic retraining"))
    c.append(("results", f"F4 costs {rr} as much training"))
    c.append(("conclusion", f"at {rr} the training cost of periodic retraining"))
    red = {k: float(((per_seed(T3, k, "alert_volume").P - per_seed(T3, k, "alert_volume").F4)
                     / per_seed(T3, k, "alert_volume").P).mean()) for k in CITIES}
    wins = [int((per_seed(T3, k, "alert_volume").F4 < per_seed(T3, k, "alert_volume").P).sum()) for k in CITIES]
    c.append(("results", f"fewer alerts in all {min(wins)} seeds of both cities, {100 * red[ph]:.0f}\\% and {100 * red[ch]:.0f}\\% fewer"))
    # ---- test 4 headline (abstract, introduction, results): per-city means on the new seeds
    t4r = pd.DataFrame(T4["runs"])
    a4 = {(a, k): m(t4r, a, k, "alert_volume") / 100 for a in ("F4", "P") for k in CITIES}
    u4 = {(a, k): m(t4r, a, k) for a in ("F4", "P") for k in CITIES}
    t4h = {t["hypothesis"]: t for t in T4["tests"]}
    sd4_p_ch = float(t4r[(t4r.arm == "P") & (t4r.city == ch)].alert_volume.std())  # in % of the records
    c.append(("abstract", f"(geometric mean ratio {t4h['H10']['geo_ratio']:.2f}; {pct(a4['F4', ph])}\\% and "
                          f"{pct(a4['F4', ch])}\\% of the records against {pct(a4['P', ph])}\\% and "
                          f"{pct(a4['P', ch])}\\%)"))
    c.append(("results", f"Its arithmetic mean alert volume is {pct(a4['F4', ph])}\\% and {pct(a4['F4', ch])}\\%, against "
                         f"{pct(a4['P', ph])}\\% and {pct(a4['P', ch])}\\% (periodic retraining is unstable on "
                         f"Chicago, $\\pm {sd4_p_ch:.2f}$), and its AUPRC {u4['F4', ph]:.2f} and "
                         f"{u4['F4', ch]:.2f}, against {u4['P', ph]:.2f} and {u4['P', ch]:.2f}"))
    c.append(("conclusion", f"pre-registered test gives {t4h['H10']['geo_ratio']:.2f} times as many alerts as periodic "
                            f"retraining and {t4h['H11']['geo_ratio']:.2f} times as many"))
    # ---- clean test
    h1 = [-hyp(T1H, h, k)["mean_diff"] for h in ("H1a", "H1b") for k in CITIES]
    c.append(("results", f"by {min(h1):.2f} to {max(h1):.2f}"))
    c.append(("results", f"local AP {m(T1, 'R', ph, 'ap_local'):.2f} without O1, {m(T1, 'RO', ph, 'ap_local'):.2f} with it"))
    c.append(("results", f"System v2's AUPRC is {-hyp(T1H, 'H2', ph)['mean_diff']:.2f} and {-hyp(T1H, 'H2', ch)['mean_diff']:.2f} below"))
    fp1 = int((per_seed(T1, ch).F > per_seed(T1, ch).P).sum())
    c.append(("results", f"AUPRC {m(T1, 'F', ph):.3f} against {m(T1, 'P', ph):.3f} for periodic retraining on Philadelphia, "
                         f"and {m(T1, 'F', ch):.3f} against {m(T1, 'P', ch):.3f} on Chicago (higher in {fp1} of 8 seeds)"))
    # ---- test 2
    d = {h: {k: hyp(T2H, h, k) for k in CITIES} for h in ("H4", "H5", "H6", "H7")}
    c.append(("results", f"beats P by ${d['H4'][ph]['mean_diff']:+.3f}$ (Philadelphia) and ${d['H4'][ch]['mean_diff']:+.3f}$ (Chicago)"))
    c.append(("results", f"F by ${d['H5'][ph]['mean_diff']:+.3f}$ and ${d['H5'][ch]['mean_diff']:+.3f}$"))
    c.append(("results", f"by ${d['H6'][ph]['mean_diff']:+.3f}$ and ${d['H6'][ch]['mean_diff']:+.3f}$ (H6"))
    c.append(("results", f"(${d['H7'][ch]['mean_diff']:+.3f}$, {d['H7'][ch]['seeds_in_favour']} of 8 seeds) but not on Philadelphia "
                         f"(${d['H7'][ph]['mean_diff']:+.3f}$, {d['H7'][ph]['seeds_in_favour']} of 8; H7)"))
    # ---- test 3
    h8 = {k: hyp(T3H, "H8", k) for k in CITIES}
    h9 = {k: hyp(T3H, "H9", k) for k in CITIES}
    c.append(("results", f"Fisher(P, F) replicates its test-2 result ({m(T3, 'FPF', ph):.3f} and {m(T3, 'FPF', ch):.3f})"))
    c.append(("results", f"raises AUPRC by ${h8[ph]['mean_diff']:+.3f}$ on Philadelphia and ${h8[ch]['mean_diff']:+.3f}$ on Chicago"))
    c.append(("results", f"a further ${h9[ph]['mean_diff']:+.3f}$ on Philadelphia ({h9[ph]['seeds_in_favour']} of 8 seeds"))
    c.append(("results", f"(${h9[ch]['mean_diff']:+.3f}$, 95\\% CI $[{h9[ch]['ci_low']:+.3f}, {h9[ch]['ci_high']:+.3f}]$"))
    c.append(("results", f"(U {m(T3, 'U', ch):.3f} against F {m(T3, 'F', ch):.3f} in test~3"))
    c.append(("results", f"({f4[ph]:.3f} and {f4[ch]:.3f})"))
    c.append(("results", f"it alerts {pct(av_f4[ph])}\\% and\n{pct(av_f4[ch])}\\% of the records, against {pct(av_p[ph])}\\% and {pct(av_p[ch])}\\%"))
    # ---- global / local
    c.append(("results", f"(AUPRC {m(T3, 'IF', ph):.2f} and {m(T3, 'IF', ch):.2f}) with a local AP of "
                         f"{max(m(T3, 'IF', k, 'ap_local') for k in CITIES):.2f}"))
    c.append(("results", f"(AP from {m(T3, 'FPF', ph, 'ap_global'):.2f} to {m(T3, 'F3', ph, 'ap_global'):.2f} on Philadelphia and "
                         f"from {m(T3, 'FPF', ch, 'ap_global'):.2f} to {m(T3, 'F3', ch, 'ap_global'):.2f} on Chicago)"))
    c.append(("results", f"({m(T3, 'FPF', ph, 'ap_local'):.2f} to {m(T3, 'F3', ph, 'ap_local'):.2f} and "
                         f"{m(T3, 'FPF', ch, 'ap_local'):.2f} to {m(T3, 'F3', ch, 'ap_local'):.2f})"))
    c.append(("results", f"wins back ({m(T3, 'F4', ph, 'ap_local'):.2f} and {m(T3, 'F4', ch, 'ap_local'):.2f})"))
    # ---- alert threshold
    c.append(("results", f"raises {spot('F4', ph, 'top_alerts'):.0f} alerts per experience with fraud on Philadelphia and "
                         f"{spot('F4', ch, 'top_alerts'):.0f} on Chicago"))
    c.append(("results", f"catches {spot('F4', ph, 'top_recall'):.2f} and {spot('F4', ch, 'top_recall'):.2f} of the fraud, and "
                         f"{100 * spot('F4', ph, 'top_precision'):.0f}\\% and {100 * spot('F4', ch, 'top_precision'):.0f}\\%"))
    c.append(("results", f"raises {spot('F4', ph, 'spot_alerts'):.0f} and {spot('F4', ch, 'spot_alerts'):.0f}\nalerts and catches "
                         f"{spot('F4', ph, 'spot_recall'):.2f} and {spot('F4', ch, 'spot_recall'):.2f} of the fraud, at a precision of "
                         f"{spot('F4', ph, 'spot_precision'):.2f} and\n{spot('F4', ch, 'spot_precision'):.2f}"))
    c.append(("results", f"gives {m(T3, 'LW4', ph):.3f} and {m(T3, 'LW4', ch):.3f}"))
    # ---- cost
    c.append(("results", f"F4 trains three models: {mins[ph]['F4']:.0f} and {mins[ch]['F4']:.0f} minutes per run, against "
                         f"{mins[ph]['P']:.0f} and {mins[ch]['P']:.0f} for periodic retraining and {mins[ph]['F']:.0f} and "
                         f"{mins[ch]['F']:.0f} for F"))
    # ---- development runs (seeds 0-4)
    tests_p = [m(t, "P", ch) for t in (T1, T2, T3, pd.DataFrame(T4["runs"]))]
    c.append(("results", f"periodic retraining reaches {dev('quarterly', ch):.2f} there, against "
                         f"{min(tests_p):.2f}--{max(tests_p):.2f} in the tests"))
    c.append(("results", f"and {dev('quarterly', ph):.2f} on Philadelphia. The other baselines reach an AUPRC of "
                         + ", ".join(f"{dev(n, ph):.2f} and {dev(n, ch):.2f} ({lab})" for n, lab in
                                     (("sft", "fine-tuning"), ("ewc", "EWC"), ("ewc_replay", "EWC with replay"),
                                      ("window", "sliding window"), ("sel", "SEL")))
                         + f" and {dev('jel', ph):.2f} and {dev('jel', ch):.2f} (JEL)"))
    av = {(n, k): 100 * dev(n, k, "alert_volume_mean") for n in ("full", "quarterly") for k in CITIES}
    c.append(("results", f"{av['full', ph]:.1f}\\% against {av['quarterly', ph]:.1f}\\% of the records on Philadelphia and "
                         f"{av['full', ch]:.1f}\\% against\n{av['quarterly', ch]:.1f}\\% on Chicago"))
    c.append(("results", f"(AUPRC {dev('replay', ph):.2f} to {dev('full', ph):.2f} and {dev('replay', ch):.2f} to {dev('full', ch):.2f})"))
    c.append(("results", f"raised our system to {dev('full_ewc', ph):.2f} and {dev('full_ewc', ch):.2f}"))
    c.append(("results", f"rolled back {dev('full', ph, 'rollbacks_mean'):.1f} and {dev('full', ch, 'rollbacks_mean'):.1f} of the 9 updates"))
    c.append(("results", f"at most {max(dev('full_ewc', k, 'rollbacks_mean') for k in CITIES):.1f} with it"))
    c.append(("results", f"AUPRC {dev('xgboost', 'elliptic'):.2f} and an alert volume of {100 * dev('xgboost', 'elliptic', 'alert_volume_mean'):.1f}\\%"))
    c.append(("results", f"chance level of {NUM['chance']['elliptic']['auprc']:.3f}"))
    row = next(line for line in (ROOT / "results" / "tables" / "per_experience.md").read_text(encoding="utf-8").splitlines()
               if line.startswith("| Elliptic | XGBoost"))
    e9, e10 = (float(x) for x in [x.strip() for x in row.strip("|").split("|")][-2:])
    c.append(("results", f"XGBoost's AUPRC drops from {e9:.2f} in $E_9$ to {e10:.2f} in $E_{{10}}$"))
    c.append(("results", f"regimes ({dev('xgboost', ph):.2f} and {dev('xgboost', ch):.2f})"))
    rep = reproduction()
    c.append(("results", f"${rep['SEL'][0]:.2f} \\pm {rep['SEL'][1]:.2f}$ for SEL"))
    c.append(("results", f"${rep['JEL'][0]:.2f} \\pm {rep['JEL'][1]:.2f}$ for JEL"))
    # ---- test 4 (alert volume, cities pooled)
    t4 = {t["hypothesis"]: t for t in T4["tests"]}
    pc = {(r["hypothesis"], r["city"]): r["geo_ratio"] for r in T4["per_city"]}
    h10, h11 = t4["H10"], t4["H11"]
    c.append(("results", f"in all {h10['units_in_favour']} (city, seed) units, with a geometric mean ratio of "
                         f"{h10['geo_ratio']:.3f} (95\\% CI $[{h10['ratio_ci_low']:.3f}, {h10['ratio_ci_high']:.3f}]$; "
                         f"H10, ratio~$< 0.8$, $p_{{\\text{{Holm}}}} = {h10['p_holm']:.3f}$), dominated by Chicago: "
                         f"{pc[('H10', ph)]:.2f} on Philadelphia and {pc[('H10', ch)]:.2f} on Chicago"))
    # F4 against the retrained-only combination without P_U (C3), descriptive
    t4r3 = pd.DataFrame(T4["runs"])
    c3 = {}
    for k in CITIES:
        s = t4r3[t4r3.city == k].pivot(index="seed", columns="arm", values="alert_volume")
        c3[k] = float(np.exp(np.log(s.F4 / s.C3).mean()))
    c.append(("results", f"F4's ratios are {c3[ph]:.2f} and {c3[ch]:.2f}"))
    lr = []
    for k in CITIES:
        s = t4r3[t4r3.city == k].pivot(index="seed", columns="arm", values="alert_volume")
        lr += list(np.log(s.F4 / s.C3))
    c3pool = float(np.exp(np.mean(lr)))
    for sec in ("abstract", "conclusion"):
        c.append((sec, f"about {c3pool:.1f} against the best retrained-only combination"))
    c.append(("results", f"in all {h11['units_in_favour']} units (ratio {h11['geo_ratio']:.3f}, 95\\% CI "
                         f"$[{h11['ratio_ci_low']:.3f}, {h11['ratio_ci_high']:.3f}]$; H11, "
                         f"$p_{{\\text{{Holm}}}} = {h11['p_holm']:.3f}$). The gain is small on Philadelphia "
                         f"({pc[('H11', ph)]:.2f}) and larger on Chicago ({pc[('H11', ch)]:.2f})"))
    # ---- ablations (seeds 0-2) and the re-rank
    c.append(("ablations", f"falls from {abl('full', ch):.2f} to {abl('no_rollback', ch):.2f} and the alert volume\nrises from "
                           f"{100 * abl('full', ch, 'alert_volume_mean'):.1f}\\% to {100 * abl('no_rollback', ch, 'alert_volume_mean'):.1f}\\%"))
    c.append(("ablations", f"helps on Chicago ({abl('full', ch):.2f} against {abl('no_gate', ch):.2f})"))
    c.append(("ablations", f"({abl('no_feedback', ch):.2f} without\nit)"))
    rc, rce, rp = dev_raw_final(ch, "full"), dev_raw_final(ch, "full_ewc"), dev_raw_final(ph, "full")
    c.append(("ablations", f"from {rc[0]:.2f} before it to {rc[1]:.2f}\nafter it ({rce[0]:.2f} to {rce[1]:.2f} with EWC) and "
                           f"Philadelphia's from {rp[0]:.2f} to {rp[1]:.2f}"))
    c.append(("ablations", f"raises AUPRC to {abl('ewc1e4', ph):.2f} and {abl('ewc1e4', ch):.2f}"))
    c.append(("ablations", f"is worse on Chicago ({abl('ewc1e5', ch):.2f})"))
    c.append(("ablations", f"raises Philadelphia's AUPRC to {abl('mask05', ph):.2f}, and $\\rho = 0.15$ lowers\nChicago's to "
                           f"{abl('mask015', ch):.2f}"))
    phil_mem = [abl(n, ph) for n in ("buf_diversity", "buf_high_error", "buf4000")]
    c.append(("ablations", f"({min(phil_mem):.2f}--{max(phil_mem):.2f})"))
    c.append(("ablations", f"(high-error {abl('buf_high_error', ch):.2f})"))
    c.append(("ablations", f"({sco('field_surprisal', ph):.2f} and {sco('field_surprisal', ch):.2f} before feedback)"))
    others = [sco(s, k) for s in ("recon_error", "isolation_forest", "latent_distance", "fused") for k in CITIES]
    if all(o < sco("field_surprisal", k) for o, k in zip(others, CITIES * 4)):
        c.append(("ablations", "Forest, the latent distance and their mean rank."))
    else:
        c.append(("ablations", "<field surprisal is not the best score on both cities>"))
    return c


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def main() -> int:
    tex = norm((ROOT / "report" / "main.tex").read_text(encoding="utf-8"))
    bad = 0
    cl = claims()
    for where, phrase in cl:
        if norm(phrase) not in tex:
            bad += 1
            print(f"MISMATCH [{where}]: expected  {norm(phrase)}")
    print(f"{len(cl) - bad}/{len(cl)} claims match the result files")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
