"""EXPLORATORY: realised false-alert rate of conformal min-p (tail, oe_max) at alpha, calibration = all past (LOO)
vs sliding window (last 2 experiences, LOO). Model always fitted on all past."""
import sys
import numpy as np
import stat_scorers2 as s2
from controltower.data.payments import load_or_prepare, build_experiences, load_yaml
from controltower.governance import build_canary
from controltower.stream_baselines import discrete_fields
ROOT, city, seeds = s2.ROOT, sys.argv[2], [int(s) for s in sys.argv[3:]]
scen = load_yaml(ROOT / "configs/scenarios/linear_spread.yaml")
rows = []
for seed in seeds:
    d = load_or_prepare(city, ROOT, seed=seed, label_free=True)
    exps = build_experiences(d, scen, np.random.default_rng(seed)); lab = (d.group >= 1000).astype(int)
    _, _, exps, _ = build_canary(exps, lab, 500, 100, np.random.default_rng(seed))
    codes, cards = discrete_fields(d, exps[0])
    for e in range(1, 10):
        fit, ev = np.concatenate(exps[:e]), exps[e]
        m = s2.CountModel(codes, cards, d.num, fit, len(d.cat_names)); m.dept = 0
        sc = m.score(ev)
        r = []
        for cal in (fit, np.concatenate(exps[max(0, e - 2):e])):
            cs = m.score(cal, loo=True)
            p = []
            for k in ("tail", "oe_max"):
                srt = np.sort(cs[k]); p.append((len(srt) - np.searchsorted(srt, sc[k], side="left") + 1) / (len(srt) + 1))
            pmin = 2 * np.minimum(*p)          # Bonferroni: valid p-value
            nrm = lab[ev] == 0
            r += [np.mean(pmin[nrm] <= 0.01), np.mean(pmin[~nrm] <= 0.01) if (~nrm).any() else np.nan]
        rows.append([seed, e + 1] + r)
a = np.array(rows, float)
print(f"EXPLORATORY {city}: alpha=0.01 Bonferroni min-p(tail,oe_max). per experience mean over seeds:")
print(" E | FPR all-past | recall all-past | FPR window2 | recall window2")
for e in range(2, 11):
    s = a[a[:, 1] == e]
    print(f"{e:2d} | {s[:,2].mean():.4f} | {np.nanmean(s[:,3]) if not np.all(np.isnan(s[:,3])) else float('nan'):.3f} | {s[:,4].mean():.4f} | {np.nanmean(s[:,5]) if not np.all(np.isnan(s[:,5])) else float('nan'):.3f}")
