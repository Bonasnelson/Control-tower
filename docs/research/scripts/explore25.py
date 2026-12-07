"""Report 25 (exploratory, changelog #66): research candidates on the test-2 runs (seeds 20-27, already seen).

    py -3.12 docs/research/scripts/explore25.py <city> <seed> [<seed> ...]   -> docs/research/explore25/<city>_s<seed>.json

Reuses the saved test-2 scores and model versions; no training. Candidates (from reports 19, 21, 22, 24):
  IF   Isolation Forest (repo baseline) as a third Fisher input
  Um   version mixture of U over its last 3 accepted versions (report 24), with U's own feedback re-rank factor
  LW   learned detector weights from the simulated analyst's labels of past alerts (report 21); LWF the same over (P, F, IF)
  FPF_IF, FPI, FPFU_IF  added in a second pass to choose between F and U as the continual input
  SPOT alert threshold at risk q (report 22), against the fixed top-1 % budget
Every number here is exploratory: the seeds were opened by test 2.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import genpareto
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import GLOBAL_ANOMALY, LOCAL_ANOMALY, load_yaml  # noqa: E402
from controltower.fusion import fisher, rank_pvalues  # noqa: E402
from controltower.stream_baselines import alert_volume, iforest_scores  # noqa: E402
from controltower.training.loop import build_model, score_records  # noqa: E402

_spec = importlib.util.spec_from_file_location("t2s", ROOT / "scripts" / "test2_stats.py")
t2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t2)

RUN = ROOT / "results" / "clean_test2"
OUT = ROOT / "docs" / "research" / "explore25"
BUDGET, Q_SPOT, U_Q, K_MIX = 0.01, 5e-3, 0.95, 3


def nlp(s):
    return -np.log(rank_pvalues(s))


def fisher_k(*ss):
    return 2 * sum(nlp(s) for s in ss)


def load_version(path: Path, data, tcfg):
    m = build_model("masked", data, tcfg)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.eval()


def mixture(models, data, idx):
    S = np.stack([score_records(m, data, idx, per_field=True) for m in models])  # K x n x fields, surprisal
    return -(logsumexp(-S, axis=0) - np.log(len(models))).sum(1)


def spot_threshold(s, q=Q_SPOT, u_q=U_Q):
    u = np.quantile(s, u_q)
    exc = s[s > u] - u
    xi, _, sigma = genpareto.fit(exc, floc=0)
    n, nu = len(s), len(exc)
    if abs(xi) < 1e-6:
        return u - sigma * np.log(q * n / nu)
    return u + sigma / xi * ((q * n / nu) ** (-xi) - 1)


def metrics(s, g):
    y = g >= GLOBAL_ANOMALY
    out = {"auprc": average_precision_score(y, s), "av80": 100 * alert_volume(s, y.astype(int), 0.8)}
    for kind, code in (("global", GLOBAL_ANOMALY), ("local", LOCAL_ANOMALY)):
        keep = (g < GLOBAL_ANOMALY) | (g == code)
        out[f"ap_{kind}"] = average_precision_score(g[keep] == code, s[keep]) if (g == code).any() else np.nan
    k = max(1, int(np.ceil(BUDGET * len(s))))
    top = np.argsort(-s, kind="stable")[:k]
    out |= {"top_alerts": k, "top_recall": y[top].sum() / y.sum(), "top_prec": y[top].mean()}
    thr = spot_threshold(s)
    a = s > thr
    out |= {"spot_alerts": int(a.sum()), "spot_recall": y[a].sum() / y.sum(), "spot_prec": y[a].mean() if a.any() else 0.0}
    return out


def run(city: str, seed: int) -> dict:
    tcfg = load_yaml(ROOT / "configs" / "train.yaml")["masked"] | {"unk_p": 0.05, "unk_k": 5}
    data, exps = t2.experiences(city, seed)
    z = {c: np.load(RUN / "scores" / f"{city}_{a}_s{seed}.npz") for c, a in t2.RUN_ARMS.items()}
    vdir = RUN / "versions"
    uvers = {int(p.stem.rsplit("_v", 1)[1]): p for p in vdir.glob(f"{city}_t2_full_ewc_unk_s{seed}_v*.pt")}
    g_all = data.group
    lw_X, lw_y, lwf_X, lwf_y, res, factor_check = [], [], [], [], {}, []
    for e in range(2, len(exps) + 1):
        idx = z["P"][f"E{e}_idx"]
        s = {c: z[c][f"E{e}_score"].astype(np.float64) for c in t2.RUN_ARMS}
        past = np.concatenate(exps[:e - 1])
        s["IF"] = iforest_scores(data, past, idx, seed=seed)
        acc = sorted(k for k in uvers if k <= e - 1)[-K_MIX:]
        models = [load_version(uvers[k], data, tcfg) for k in acc]
        raw = score_records(models[-1], data, idx)
        fac = s["U"] / np.maximum(raw, 1e-12)  # U's feedback re-rank multiplier (1 or 1 - gamma)
        factor_check.append(float(np.abs(fac - np.round(fac * 2) / 2).max()))
        s["Um"] = mixture(models, data, idx) * np.round(fac * 2) / 2
        arms = {"FPF": fisher_k(s["P"], s["F"]), "FPU": fisher_k(s["P"], s["U"]),
                "FPU_IF": fisher_k(s["P"], s["U"], s["IF"]), "FPUm": fisher_k(s["P"], s["Um"]),
                "FPUm_IF": fisher_k(s["P"], s["Um"], s["IF"]), "U": s["U"], "Um": s["Um"], "IF": s["IF"],
                "FPF_IF": fisher_k(s["P"], s["F"], s["IF"]), "FPI": fisher_k(s["P"], s["IF"]),
                "FPFU_IF": fisher_k(s["P"], s["F"], s["U"], s["IF"])}
        X = np.column_stack([nlp(s["P"]), nlp(s["U"]), nlp(s["IF"])])
        w = np.ones(3)
        if len(lw_y) and min(np.sum(lw_y), len(lw_y) - np.sum(lw_y)) >= 3:
            clf = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack(lw_X), np.asarray(lw_y))
            w = np.clip(clf.coef_[0], 0, None)
            w = w / w.sum() * 3 if w.sum() > 0 else np.ones(3)
        arms["LW"] = X @ w
        XF = np.column_stack([nlp(s["P"]), nlp(s["F"]), nlp(s["IF"])])
        wf = np.ones(3)
        if len(lwf_y) and min(np.sum(lwf_y), len(lwf_y) - np.sum(lwf_y)) >= 3:
            cf = LogisticRegression(C=1.0, max_iter=1000).fit(np.vstack(lwf_X), np.asarray(lwf_y))
            wf = np.clip(cf.coef_[0], 0, None)
            wf = wf / wf.sum() * 3 if wf.sum() > 0 else np.ones(3)
        arms["LWF"] = XF @ wf
        topf = np.argsort(-arms["LWF"], kind="stable")[:max(1, int(np.ceil(BUDGET * len(idx))))]
        lwf_X.append(XF[topf])
        lwf_y.extend((g_all[idx][topf] >= GLOBAL_ANOMALY).astype(int).tolist())
        k = max(1, int(np.ceil(BUDGET * len(idx))))
        top = np.argsort(-arms["LW"], kind="stable")[:k]  # the analyst reviews the alerts of the score in use
        lw_X.append(X[top])
        lw_y.extend((g_all[idx][top] >= GLOBAL_ANOMALY).astype(int).tolist())
        g = g_all[idx]
        if not (g >= GLOBAL_ANOMALY).any():
            continue
        for name, sc in arms.items():
            for m, v in metrics(sc, g).items():
                res.setdefault(name, {}).setdefault(m, []).append(float(v))
        res.setdefault("_w", {}).setdefault("w", []).append(w.tolist())
    out = {"city": city, "seed": seed, "factor_err_max": max(factor_check),
           "arms": {a: {m: (float(np.nanmean(v)) if m != "w" else v) for m, v in d.items()} for a, d in res.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{city}_s{seed}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    for sd in sys.argv[2:]:
        r = run(sys.argv[1], int(sd))
        print(sys.argv[1], sd, "factor_err", round(r["factor_err_max"], 4),
              {a: round(d["auprc"], 3) for a, d in r["arms"].items() if a != "_w"}, flush=True)
