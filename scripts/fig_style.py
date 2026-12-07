"""One figure style for the report: fonts, sizes and a fixed colour + marker per method.

Okabe-Ito colours (Wong, Nature Methods 8:441, 2011), colour-blind safe; every method also has its own marker,
so colour is never the only cue. Text is Times-like at 8-9 pt, the same face as the report (10 pt, times).
Used by scripts/make_figures.py; checked with the scientific-visualization skill's palette_audit.py.
"""
from __future__ import annotations

import matplotlib as mpl

TEXT_WIDTH_IN = 5.5  # NeurIPS template text width

RC = {
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#333333", "axes.labelcolor": "#111111", "xtick.color": "#333333", "ytick.color": "#333333",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": False, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "lines.linewidth": 1.4,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02, "figure.dpi": 150, "savefig.dpi": 300,
}

# code -> (label, colour, marker, filled). Same entity, same look, in every figure.
METHOD = {
    "P":   ("Periodic retraining (P)",          "#0072B2", "s", True),
    "Pb":  ("Periodic, other model seed (P')",  "#56B4E9", "s", False),
    "PU":  ("Periodic + [UNK] prior (P_U)",     "#56B4E9", "D", True),
    "F":   ("System + EWC (F)",             "#009E73", "^", True),
    "U":   ("F + [UNK] prior (U)",              "#E69F00", "v", True),
    "IF":  ("Isolation Forest (IF)",            "#CC79A7", "X", True),
    "FPF": ("Fisher(P, F)",                     "#7F7F7F", "o", False),
    "F3":  ("Fisher(P, F, IF)",                 "#4D4D4D", "o", False),
    "F4":  ("Final detector F4",                "#D55E00", "o", True),
    "C4":  ("Matched control C4",               "#000000", "o", False),
    "C3":  ("Fisher(P, P', IF)",                "#7F7F7F", "h", False),
}
ACCENT = METHOD["F4"][1]
NEUTRAL = "#9A9A9A"


def use() -> None:
    mpl.rcParams.update(RC)


def marker_kw(code: str, size: float = 4.5) -> dict:
    _, c, m, filled = METHOD[code]
    return {"color": c, "marker": m, "markersize": size, "markeredgecolor": c,
            "markerfacecolor": c if filled else "white", "markeredgewidth": 0.9}
