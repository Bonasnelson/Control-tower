"""Figures of the report, drawn only from saved results and the rebuilt streams (never hand-edited numbers).

    python scripts/make_figures.py            # -> report/figures/{stream,test3_arms}.pdf, fusion_example.tex
    python scripts/make_figures.py --out DIR  # write elsewhere (e.g. a preview; also writes PNG previews)

* stream.pdf        department mix and known fraud per experience (test-3 stream, seed 28; Elliptic: seed 0 run)
* test3_arms.pdf    AUPRC and AV@80 of every test-3 arm, seeds 28-35 (results/clean_test3/stats.json)
* fusion_example.tex  TikZ: Fisher fusion on two real injected anomalies, and the alert card (reason codes) of
                      one of them, from the saved test-3 scores and audit log (Philadelphia, seed 28, E5)
Style and the fixed colour/marker per method: scripts/fig_style.py.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import fig_style as fs  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import GLOBAL_ANOMALY, LOCAL_ANOMALY  # noqa: E402
from controltower.fusion import fisher, rank_pvalues  # noqa: E402
from controltower.stream_baselines import iforest_scores  # noqa: E402

CITIES = (("philadelphia", "Philadelphia"), ("chicago", "Chicago"))
T3 = ROOT / "results" / "clean_test3"
EXAMPLE = ("philadelphia", 28, 5)  # city, seed, experience of the worked example
PREVIEW = False


def _t2():
    spec = importlib.util.spec_from_file_location("test2_stats", ROOT / "scripts" / "test2_stats.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    if PREVIEW:
        fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------------------------------------- stream
DECAY_C, OTHER_C, FRAUD_C = "#F0E442", ("#C9D3DD", "#AEBCCA"), "#111111"


def stream(out: Path) -> Path:
    t2 = _t2()
    fig, axes = plt.subplots(1, 3, figsize=(fs.TEXT_WIDTH_IN, 1.7), gridspec_kw={"width_ratios": [1, 1, 1]})
    e = np.arange(1, 11)
    for ax, (city, title) in zip(axes[:2], CITIES):
        data, exps = t2.experiences(city, 28)
        k = len(data.dept_names)
        counts = np.array([np.bincount(data.group[x][data.group[x] < k], minlength=k) for x in exps])
        fraud = np.array([(data.group[x] >= GLOBAL_ANOMALY).sum() for x in exps])
        order = [data.target_group] + [g for g in range(k) if g != data.target_group]
        bottom = np.zeros(len(exps))
        for j, g in enumerate(order):
            c = DECAY_C if g == data.target_group else OTHER_C[j % 2]
            ax.bar(e, counts[:, g] / 1000, bottom=bottom, width=0.78, color=c, edgecolor="white", lw=0.3,
                   label="discontinued department" if j == 0 else ("other departments" if j == 1 else None))
            bottom += counts[:, g] / 1000
        top = bottom + fraud / 1000
        for x, f, y in zip(e, fraud, top):
            if f:
                ax.annotate(f"{f}", (x, y), xytext=(0, 1.5), textcoords="offset points", ha="center", va="bottom",
                            fontsize=6.5, color=FRAUD_C)
        ax.set_title(title)
        ax.set_ylim(0, 11.2)
    axes[0].set_ylabel("records (thousands)")
    # Elliptic: the seed-0 run of our system (results/final); illicit = known fraud
    el = pd.read_csv(ROOT / "results" / "final" / "elliptic_full_s0.csv").sort_values("experience")
    ax = axes[2]
    ax.bar(el.experience, (el.n - el.n_fraud) / 1000, width=0.78, color="#C4C4C4", edgecolor="white", lw=0.3,
           label="licit or unknown")
    ax.bar(el.experience, el.n_fraud / 1000, bottom=(el.n - el.n_fraud) / 1000, width=0.78, color="#555555",
           edgecolor="white", lw=0.3, label="illicit (known fraud)")
    ax.set_ylim(0, 35)
    ax.set_yticks([0, 10, 20, 30])
    share = float(el.n_fraud.sum() / el.n.sum())
    ax.annotate(f"illicit\n({100 * share:.0f}%)", xy=(2, float(el.n.iloc[1]) / 1000), xytext=(3.4, 28.5), ha="center",
                va="center", fontsize=6.5, color="#333333",
                arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#555555"})
    ax.annotate("dark-market\nshutdown\n(step 43)", xy=(8.6, 27.8), xytext=(6.4, 27.0), ha="center", va="center",
                fontsize=6.5, color="#333333", arrowprops={"arrowstyle": "->", "lw": 0.6, "color": "#555555"})
    ax.set_title("Elliptic")
    for a in axes:
        a.set_xticks(e, [f"$E_{{{i}}}$" if i in (1, 5, 10) else str(i) for i in e])
        a.tick_params(axis="x", labelsize=7)
        a.set_xlim(0.4, 10.6)
        a.set_xlabel("experience")
    h1, l1 = axes[0].get_legend_handles_labels()
    h3, l3 = axes[2].get_legend_handles_labels()
    fig.tight_layout(w_pad=0.6, rect=(0, 0.09, 1, 1))
    fig.legend(h1 + h3, l1 + l3, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.0, columnspacing=1.0)
    return _save(fig, out / "stream.pdf")


# ----------------------------------------------------------------------------------------------------- test 3 arms
def test3_arms(out: Path) -> Path:
    """AUPRC and AV@80 of every test-3 arm: one dot per seed, mean and std over the 8 seeds."""
    runs = pd.DataFrame(json.loads((T3 / "stats.json").read_text())["runs"])
    order = ["IF", "P", "F", "U", "FPF", "F3", "F4"]
    fig, axes = plt.subplots(1, 4, figsize=(fs.TEXT_WIDTH_IN, 1.95), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1.25, 1.25]})
    rng = np.random.default_rng(0)  # vertical jitter only, so that overlapping seeds stay visible
    panels = [(c, t, "auprc") for c, t in CITIES] + [(c, t, "alert_volume") for c, t in CITIES]
    for ax, (city, title, col) in zip(axes, panels):
        for i, code in enumerate(order):
            v = runs[(runs.city == city) & (runs.arm == code)][col].to_numpy()
            kw = fs.marker_kw(code)
            ax.scatter(v, i + rng.uniform(-0.2, 0.2, len(v)), s=6, color=kw["color"], alpha=0.35, lw=0, zorder=2)
            mu, sd = v.mean(), v.std(ddof=1)
            lo = mu - sd if col == "auprc" else max(mu - sd, 0.1)  # log axis: clip at its left edge
            ax.plot([lo, mu + sd], [i, i], color=kw["color"], lw=1.2, zorder=3, solid_capstyle="butt")
            ax.plot([mu], [i], ls="none", zorder=4, **kw)
            if col == "alert_volume" and code in ("P", "F4"):
                ax.annotate(f"{mu:.2f}", (mu + sd, i), xytext=(3, 0), textcoords="offset points", va="center", ha="left",
                            fontsize=7, color="#111111")
            if col == "auprc" and code == "F4":
                ax.annotate(f"{mu:.3f}", (mu - sd, i), xytext=(-4, 0), textcoords="offset points", ha="right", va="center",
                            fontsize=7, color="#111111")
        ax.axhspan(3.5, 6.5, color="#f2f2f2", zorder=0, lw=0)
        ax.set_title(f"{title}", fontsize=8.5)
        ax.grid(axis="x")
        if col == "auprc":
            ax.set_xlim(0.15, 1.0)
            ax.set_xticks([0.2, 0.6, 1.0])
        else:
            ax.set_xscale("log")
            ax.set_xlim(0.1, 60)
            ax.set_xticks([0.1, 1, 10], ["0.1", "1", "10"])
    axes[0].set_ylim(len(order) - 0.5, -0.6)
    axes[0].set_yticks(range(len(order)), [fs.METHOD[c][0] for c in order])
    for t, c in zip(axes[0].get_yticklabels(), order):
        t.set_fontweight("bold" if c == "F4" else "normal")
    fig.text(0.39, -0.01, "AUPRC (higher is better)", ha="center", fontsize=8.5)
    fig.text(0.77, -0.01, "AV@80%: % of records alerted (log; lower is better)", ha="center", fontsize=8.5)
    fig.tight_layout(w_pad=0.5)
    return _save(fig, out / "test3_arms.pdf")


# ------------------------------------------------------------------------------------------ fusion example (TikZ)
FIELD_LABEL = {"fm": "fiscal month", "dept": "department", "char_": "character code", "sub_obj": "sub-object code",
               "vendor_name": "vendor", "doc_ref_no_prefix": "document prefix", "contract_number": "contract number",
               "transaction_amount": "amount"}
TEX_COLOR = {c: fs.METHOD[c][1].lstrip("#") for c in ("P", "F", "U", "IF", "F4")}


def _tex(s: str) -> str:
    return s.replace("&", r"\&").replace("_", r"\_").replace("#", r"\#").replace("%", r"\%")


def fusion_example(out: Path) -> Path:
    city, seed, e = EXAMPLE
    t2 = _t2()
    data, exps = t2.experiences(city, seed)
    idx = exps[e - 1]
    z = {c: np.load(T3 / "scores" / f"{city}_t3_{a}_s{seed}.npz") for c, a in
         (("P", "periodic"), ("F", "full_ewc"), ("U", "full_ewc_unk"))}
    s = {c: z[c][f"E{e}_score"].astype(np.float64) for c in z}
    assert np.array_equal(z["P"][f"E{e}_idx"], idx)
    s["IF"] = iforest_scores(data, np.concatenate(exps[:e - 1]), idx, seed=seed)
    s["F4"] = fisher(s["P"], s["F"], s["U"], s["IF"])
    rank = {c: (-v).argsort(kind="stable").argsort() + 1 for c, v in s.items()}
    p = {c: rank_pvalues(v) for c, v in s.items() if c != "F4"}
    n, budget = len(idx), int(np.ceil(0.01 * len(idx)))
    g = data.group[idx]
    # record A: the local anomaly that IF ranks worst among those F4 alerts on; record B: the global anomaly
    # that one continual input ranks worst among those F4 alerts on (fusion recovers what one input misses)
    loc = np.where((g == LOCAL_ANOMALY) & (rank["F4"] <= budget))[0]
    glo = np.where((g == GLOBAL_ANOMALY) & (rank["F4"] <= budget))[0]
    a = loc[np.argmax(rank["IF"][loc])]
    b = glo[np.argmax(np.maximum(rank["F"][glo], rank["U"][glo]))]
    # the alert card: record A's reason codes from F's own alert in the saved audit log
    audit = json.loads((T3 / f"{city}_t3_full_ewc_s{seed}_audit.json").read_text())
    rev = next(r for r in audit["analyst_reviews"] if r["experience"] == e)
    alert = next((x for x in rev["alerts"] if x["row"] == int(idx[a])), None)
    assert alert is not None, "record A was not among F's own alerts: pick another example"
    row = int(idx[a])
    fields = []
    for j, name in enumerate(data.cat_names):
        v = str(data.vocab[name][data.cat[row, j]])
        fields.append((name, v if len(v) <= 22 else v[:20] + "..."))
    reasons = alert["reasons"]

    def cell(c, i):
        r = int(rank[c][i])
        hit = r <= budget
        txt = f"{r:,}".replace(",", "{,}")
        return (rf"\textbf{{{txt}}}" if hit else txt) + (r"\,\checkmark" if hit else r"\,$\times$")

    rows = []
    for c, lab in (("P", "P"), ("F", "F"), ("U", "U"), ("IF", "IF")):
        rows.append(rf"\textcolor{{fig{c}}}{{$\blacksquare$}}~{lab} & {cell(c, a)} & "
                    rf"${p[c][a]:.4f}$ & {cell(c, b)} & ${p[c][b]:.4f}$ \\")
    card = []
    for name, v in fields:
        k = reasons.index(name) + 1 if name in reasons else None
        mark = rf"\reasonbadge{{{k}}}" if k else r"\phantom{\reasonbadge{0}}"
        line = rf"\mbox{{{mark}~{FIELD_LABEL.get(name, name)}: \texttt{{{_tex(v)}}}}}"
        card.append(rf"\textbf{{{line}}}" if k else line)
    colordefs = "".join(rf"\definecolor{{fig{c}}}{{HTML}}{{{h}}}" for c, h in TEX_COLOR.items())
    tex = rf"""% generated by scripts/make_figures.py: do not edit by hand
% Worked example of the final detector F4 = Fisher(P, F, U, IF) and an alert card with reason codes.
% {city.title()}, seed {seed} (test 3), experience E{e}: n = {n} records, 1% budget = {budget} alerts.
\begin{{figure}}[t]
\centering\footnotesize
{colordefs}
\newcommand{{\reasonbadge}}[1]{{\tikz[baseline=(c.base)]\node[circle,fill=figF,text=white,inner sep=0.6pt,minimum size=8pt,font=\tiny\bfseries](c){{#1}};}}
\begin{{tikzpicture}}[>={{Stealth[length=1.5mm]}}]
\node[anchor=north west, inner sep=0] (tab) at (0,0) {{%
\setlength{{\tabcolsep}}{{3pt}}%
\begin{{tabular}}{{lrrrr}}
 & \multicolumn{{2}}{{c}}{{\textbf{{A}}: local anomaly}} & \multicolumn{{2}}{{c}}{{\textbf{{B}}: global anomaly}} \\
input & rank & $p$ & rank & $p$ \\ \hline
{chr(10).join(rows)}
\hline
\textcolor{{figF4}}{{$\bullet$}}~\textbf{{F4}} & {cell('F4', a)} & & {cell('F4', b)} & \\
\end{{tabular}}}};
\node[anchor=north west, draw=black!25, fill=black!3, rounded corners=2pt, inner sep=4pt, text width=5.4cm,
      align=left] (card) at ([xshift=6mm]tab.north east) {{%
\textbf{{Alert on record A}} \hfill {{\color{{figF4}}\faBell}}\\[1pt]
{(chr(10) + r'\\' + chr(10)).join(card)}}};
\draw[->, black!50] ([yshift=1.3ex]tab.south east) to[out=0,in=180] (card.west);
\end{{tikzpicture}}
\caption{{The final detector on two injected anomalies ({city.title()}, test~3, seed {seed}, experience $E_{e}$,
{n:,} records; \checkmark{{}} marks a rank within the 1\% alert budget of ${budget}$ records). Each input ranks the
records by its own score; the rank gives a $p$-value, and Fisher's rule (Eq.~\eqref{{eq:fisher}}) adds their
logarithms. Isolation Forest misses the local anomaly A (rank {int(rank['IF'][a]):,}), and
{'F' if rank['F'][b] >= rank['U'][b] else 'U'} ranks the global anomaly B only {int(max(rank['F'][b], rank['U'][b])):,}th,
but F4 alerts on both. A and B are chosen, among the anomalies F4 catches, as those IF (A) or a continual input
(B) ranks lowest: illustrative, not typical. Right: the alert card for A; the numbered fields are F's three reason
codes, the fields with the largest surprisal $\ell_j$.}}
\label{{fig:fusion}}
\end{{figure}}
""".replace("{,}", "{,}")
    path = out / "fusion_example.tex"
    for num in (f"{n:,}", f"{int(rank['IF'][a]):,}", f"{int(max(rank['F'][b], rank['U'][b])):,}"):
        if "," in num:
            tex = tex.replace(num + " ", num.replace(",", "{,}") + " ").replace(num + ")", num.replace(",", "{,}") + ")")
            tex = tex.replace(num + "th", num.replace(",", "{,}") + "th")
    path.write_text(tex, encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    global PREVIEW
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "report" / "figures")
    ap.add_argument("--only", nargs="*", default=None, help="stream test3_arms fusion_example")
    a = ap.parse_args(argv)
    PREVIEW = a.out.resolve() != (ROOT / "report" / "figures").resolve()
    a.out.mkdir(parents=True, exist_ok=True)
    fs.use()
    for name, fn in (("stream", stream), ("test3_arms", test3_arms), ("fusion_example", fusion_example)):
        if a.only is None or name in a.only:
            print(fn(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
