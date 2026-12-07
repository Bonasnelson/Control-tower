"""EXPLORATORY (seeds 10-17 seen): fuse saved neural scores with count-based tail / OE scores.
usage: py -3.12 fuse_neural.py ROOT city arm seed...  p-values = within-batch empirical ranks (label-free)."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score as AP
import stat_scorers2 as s2   # ROOT = argv[1] inside
from controltower.data.payments import load_or_prepare, build_experiences, load_yaml
from controltower.governance import build_canary
from controltower.stream_baselines import discrete_fields
ROOT, city, arm, seeds = s2.ROOT, sys.argv[2], sys.argv[3], [int(s) for s in sys.argv[4:]]
scen = load_yaml(ROOT / "configs/scenarios/linear_spread.yaml")
pv = lambda s: (len(s) - rankdata(s, method="min") + 1) / len(s)   # upper-tail rank p-value
res = {}
for seed in seeds:
    d = load_or_prepare(city, ROOT, seed=seed, label_free=True)
    dept = d.cat_names.index("dept" if city == "philadelphia" else "department_name")
    exps = build_experiences(d, scen, np.random.default_rng(seed)); lab = (d.group >= 1000).astype(int)
    _, _, exps, _ = build_canary(exps, lab, 500, 100, np.random.default_rng(seed))
    codes, cards = discrete_fields(d, exps[0])
    z = np.load(ROOT / "results/clean_test/scores" / f"{city}_{arm}_s{seed}.npz")
    for e in range(4, 10):
        fit, ev = np.concatenate(exps[:e]), exps[e]
        assert np.array_equal(z[f"E{e+1}_idx"], ev)
        m = s2.CountModel(codes, cards, d.num, fit, len(d.cat_names)); m.dept = dept
        sc = m.score(ev); nn = z[f"E{e+1}_score"].astype(float)
        P = {"nn": pv(nn), "tail": pv(sc["tail"]), "oe": pv(sc["oe_max"])}
        out = {"neural": nn,
               "minp[nn,tail]": -np.log(np.minimum(P["nn"], P["tail"])),
               "minp[nn,oe]": -np.log(np.minimum(P["nn"], P["oe"])),
               "minp[nn,tail,oe]": -np.log(np.min([P["nn"], P["tail"], P["oe"]], 0)),
               "minp[tail,oe]": -np.log(np.minimum(P["tail"], P["oe"]))}
        g = d.group[ev]
        for k, s in out.items():
            rr = res.setdefault(k, {"all": [], "global": [], "local": []})
            rr["all"].append(AP(g >= 1000, s))
            for kind, code in (("global", 1000), ("local", 2000)):
                keep = (g < 1000) | (g == code); rr[kind].append(AP(g[keep] == code, s[keep]))
print(f"EXPLORATORY {city} {arm} seeds {seeds}: mean AP E5-E10 (all / global / local)")
for k, rr in res.items():
    a = np.array(rr["all"]).reshape(len(seeds), -1).mean(1)
    print(f"  {k:20s} {np.mean(rr['all']):.3f} ({np.mean(rr['global']):.3f}/{np.mean(rr['local']):.3f}) seed-sd {a.std(ddof=1):.3f}")
