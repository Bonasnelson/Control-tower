"""EXPLORATORY (seeds 10-17 already seen). Label-free count-based scorers fitted on past experiences E1..E_{e-1}.
usage: py -3.12 stat_scorers2.py ROOT city seed [seed ...]"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "src"))
from controltower.data.payments import load_or_prepare, build_experiences, load_yaml
from controltower.governance import build_canary
from controltower.stream_baselines import discrete_fields, chowliu_scores


def lookup(keys, counts, q):
    pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
    return np.where(keys[pos] == q, counts[pos], 0.0)


class CountModel:
    """Marginal + pairwise counts of the discrete fields; numeric field kept raw for an exact tail term.
    ``score(idx, loo)``: loo=True removes the record itself from every count (exact leave-one-out,
    used to score calibration records drawn from the fit set)."""

    def __init__(self, codes, cards, num, fit, n_cat):
        self.codes, self.cards, self.num, self.n_cat = codes, cards, num, n_cat
        x = codes[fit]; self.n = len(x); self.f = x.shape[1]
        self.marg = [np.bincount(x[:, j], minlength=cards[j]).astype(float) for j in range(self.f)]
        self.pairs = {}
        for a in range(self.f):
            for b in range(a + 1, self.f):
                k, c = np.unique(x[:, a] * cards[b] + x[:, b], return_counts=True)
                self.pairs[a, b] = (k, c.astype(float))
        self.srt = np.sort(num[fit, 0])
        self.tree = self._chowliu_tree()

    def _chowliu_tree(self):
        f, n, mi = self.f, self.n, np.zeros((self.f, self.f))
        for (a, b), (k, j) in self.pairs.items():
            pa, pb = self.marg[a][k // self.cards[b]], self.marg[b][k % self.cards[b]]
            mi[a, b] = mi[b, a] = float((j / n * np.log(j * n / (pa * pb))).sum())
        parent, in_tree = {}, {0}
        while len(in_tree) < f:
            best = max(((mi[a, b], a, b) for a in in_tree for b in range(f) if b not in in_tree))
            parent[best[2]] = best[1]; in_tree.add(best[2])
        return parent

    def _pc(self, y, a, b, loo):
        k, c = self.pairs[min(a, b), max(a, b)]
        lo, hi = min(a, b), max(a, b)
        return lookup(k, c, y[:, lo] * self.cards[hi] + y[:, hi]) - loo

    def score(self, idx, loo=False):
        y, L = self.codes[idx], float(loo)
        n = self.n - L
        cy = np.column_stack([self.marg[j][y[:, j]] for j in range(self.f)]) - L
        out = {}
        # exact upper-tail p-value of the amount (no binning)
        ge = len(self.srt) - np.searchsorted(self.srt, self.num[idx, 0], side="left") - L
        out["tail"] = -np.log((ge + 1) / (n + 1))
        # marginal surprisal of categorical fields, add-1
        cards = np.array(self.cards)
        out["marg_cat_sum"] = -np.log((cy[:, :self.n_cat] + 1) / (n + cards[:self.n_cat])).sum(1)
        # observed-vs-expected log ratio per pair: OE_ab = log((E_ab + 1)/(c_ab + 1)), E_ab = c_a c_b / n
        oe = []
        for a in range(self.f):
            for b in range(a + 1, self.f):
                cab = self._pc(y, a, b, L)
                oe.append(np.log((cy[:, a] * cy[:, b] / n + 1) / (cab + 1)))
        oe = np.column_stack(oe)
        out["oe_max"] = oe.max(1)
        out["oe_sum+"] = np.clip(oe, 0, None).sum(1)
        # department-conditional naive-Bayes ratio with hierarchical (Dirichlet) backoff to the marginal:
        # p(x_j | dept) = (c(dept,x_j) + beta p(x_j)) / (c(dept) + beta);  score = sum_j -log p(x_j|dept)/p(x_j)
        d0, beta = 0, 10.0  # field 0 is the department in both cities? (checked by caller)
        s = 0.0
        for j in range(self.f):
            if j == self.dept:
                continue
            pj = (cy[:, j] + 1) / (n + self.cards[j])
            cdj = self._pc(y, self.dept, j, L)
            s = s + (-np.log((cdj + beta * pj) / (cy[:, self.dept] + beta)) + np.log(pj))
        out["dept_nb"] = s
        # Chow-Liu, two smoothing choices: add-1 (baseline) vs Dirichlet backoff to the child's marginal
        for name, mode in (("cl_add1", "add"), ("cl_backoff", "backoff")):
            s = -np.log((cy[:, 0] + 1) / (n + self.cards[0]))
            for ch, pa in self.tree.items():
                cpc = self._pc(y, pa, ch, L)
                if mode == "add":
                    s = s - np.log((cpc + 1) / (cy[:, pa] + self.cards[ch]))
                else:
                    pch = (cy[:, ch] + 1) / (n + self.cards[ch])
                    s = s - np.log((cpc + beta * pch) / (cy[:, pa] + beta))
            out[name] = s
        return out


def evaluate(city, seeds, ncal=10**9):
    scen = load_yaml(ROOT / "configs" / "scenarios" / "linear_spread.yaml")
    res = {}
    for seed in seeds:
        d = load_or_prepare(city, ROOT, seed=seed, label_free=True)
        dept = d.cat_names.index("dept" if city == "philadelphia" else "department_name")
        exps = build_experiences(d, scen, np.random.default_rng(seed))
        labels = (d.group >= 1000).astype(np.int64)
        _, _, exps, _ = build_canary(exps, labels, 500, 100, np.random.default_rng(seed))
        codes, cards = discrete_fields(d, exps[0])
        rng = np.random.default_rng(seed)
        for e in range(4, 10):
            fit, ev = np.concatenate(exps[:e]), exps[e]
            m = CountModel(codes, cards, d.num, fit, len(d.cat_names)); m.dept = dept
            sc = m.score(ev)
            sc["cl_baseline_check"] = chowliu_scores(codes, cards, fit, ev)
            # conformal p-values from a leave-one-out calibration sample of the (unlabelled) past
            cal = rng.choice(fit, min(ncal, len(fit)), replace=False)
            cs = m.score(cal, loo=True)
            pv = {}
            for k in ("tail", "oe_sum+", "dept_nb", "oe_max", "marg_cat_sum", "cl_backoff"):
                srt = np.sort(cs[k])
                pv[k] = (len(srt) - np.searchsorted(srt, sc[k], side="left") + 1) / (len(srt) + 1)
            fisher = lambda ks: -2 * sum(np.log(pv[k]) for k in ks)
            minp = lambda ks: -np.log(np.min([pv[k] for k in ks], axis=0) * len(ks))  # Bonferroni-min
            sc["F[tail,oe_sum+]"] = fisher(["tail", "oe_sum+"])
            sc["F[tail,dept_nb]"] = fisher(["tail", "dept_nb"])
            sc["F[tail,dept_nb,marg]"] = fisher(["tail", "dept_nb", "marg_cat_sum"])
            sc["F[tail,oe_sum+,dept_nb,marg]"] = fisher(["tail", "oe_sum+", "dept_nb", "marg_cat_sum"])
            sc["minp[tail,dept_nb,marg]"] = minp(["tail", "dept_nb", "marg_cat_sum"])
            sc["minp[tail,oe_sum+,marg]"] = minp(["tail", "oe_sum+", "marg_cat_sum"])
            sc["F[tail,oe_max]"] = fisher(["tail", "oe_max"])
            sc["F[tail,oe_max,marg]"] = fisher(["tail", "oe_max", "marg_cat_sum"])
            sc["minp[tail,oe_max]"] = minp(["tail", "oe_max"])
            sc["minp[tail,oe_max,marg]"] = minp(["tail", "oe_max", "marg_cat_sum"])
            sc["cl_backoff+tail"] = sc["cl_backoff"] + sc["tail"]
            sc["F[cl_backoff,tail]"] = fisher(["cl_backoff", "tail"])
            g = d.group[ev]
            for k, s in sc.items():
                rr = res.setdefault(k, {"all": [], "global": [], "local": []})
                rr["all"].append(average_precision_score(g >= 1000, s))
                for kind, code in (("global", 1000), ("local", 2000)):
                    keep = (g < 1000) | (g == code)
                    rr[kind].append(average_precision_score(g[keep] == code, s[keep]))
        if seed == seeds[0]:
            print("Chow-Liu tree (child<-parent):", {(names := d.cat_names + d.num_names)[c]: names[p] for c, p in m.tree.items()})
    print(f"EXPLORATORY {city} seeds {seeds}: mean AP over E5-E10 x seeds (all / global / local)")
    for k, rr in res.items():
        a = np.array(rr["all"]).reshape(len(seeds), -1).mean(1)
        print(f"  {k:32s} {np.mean(rr['all']):.3f} ({np.mean(rr['global']):.3f}/{np.mean(rr['local']):.3f})  seed-sd {a.std(ddof=1) if len(seeds) > 1 else 0:.3f}")


if __name__ == "__main__":
    evaluate(sys.argv[2], [int(s) for s in sys.argv[3:]])
