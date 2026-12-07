import sys, numpy as np
ROOT = sys.argv[1]; sys.path.insert(0, ROOT + "/src")
from controltower.data.payments import load_or_prepare
from sklearn.metrics import average_precision_score as AP
from scipy.stats import norm, rankdata
SEEDS = range(10, 18); EXPS = range(5, 11)
ARMS = ["t_periodic", "t_full_ewc", "t_chowliu", "t_ewc_replay", "t_ours_v2"]
def load(city, arm, s): return np.load(f"{ROOT}/results/clean_test/scores/{city}_{arm}_s{s}.npz")
def ecdf_p(x):   # conformal-style upper-tail p-value within experience (transductive, label-free)
    r = rankdata(-x, method="max"); return r / (len(x) + 1)
def z(x): m = np.median(x); s = 1.4826*np.median(np.abs(x-m)) + 1e-12; return (x-m)/s
def fusions(S):  # S: dict arm->score (aligned)
    out = {}
    P = {a: ecdf_p(v) for a, v in S.items()}
    for name, arms in [("per+F", ["t_periodic","t_full_ewc"]), ("per+CL", ["t_periodic","t_chowliu"]),
                       ("F+CL", ["t_full_ewc","t_chowliu"]), ("per+F+CL", ["t_periodic","t_full_ewc","t_chowliu"])]:
        k = len(arms)
        out[name+"|rank"] = np.mean([1-P[a] for a in arms], 0)
        out[name+"|fisher"] = -2*np.sum([np.log(P[a]) for a in arms], 0)
        out[name+"|stouffer"] = np.sum([norm.isf(P[a]) for a in arms], 0)
        out[name+"|cauchy"] = np.mean([np.tan((0.5-P[a])*np.pi) for a in arms], 0)
        out[name+"|hmp"] = -1/np.mean([1/P[a] for a in arms], 0)  # higher = more anomalous
        out[name+"|min_p"] = -np.min([P[a] for a in arms], 0)
        out[name+"|robz_sum"] = np.sum([z(S[a]) for a in arms], 0)
        out[name+"|rawsum"] = np.sum([S[a] for a in arms], 0)
        # label-free agreement weighting: weight = mean Spearman corr with other members (on normal-assumed bulk)
    return out
res = {}
for city in ["philadelphia", "chicago"]:
    for s in SEEDS:
        d = load_or_prepare(city, ROOT, seed=s, label_free=True); g = np.asarray(d.group)
        F = {a: load(city, a, s) for a in ARMS}
        for e in EXPS:
            idx = F["t_periodic"][f"E{e}_idx"]
            S = {}
            for a in ARMS:
                ia, sa = F[a][f"E{e}_idx"], F[a][f"E{e}_score"]
                assert np.array_equal(ia, idx), (a, e)
                S[a] = sa.astype(np.float64)
            gg = g[idx]; y = gg >= 1000
            cands = {a: S[a] for a in ARMS}; cands.update(fusions(S))
            for n, sc in cands.items():
                nm = ~y
                for typ, msk in [("all", y), ("glob", gg == 1000), ("loc", gg == 2000)]:
                    sel = nm | msk
                    res.setdefault((city, n, typ), []).append(AP(msk[sel], sc[sel]))
for city in ["philadelphia", "chicago"]:
    print("==", city)
    names = sorted({k[1] for k in res if k[0] == city}, key=lambda n: -np.mean(res[(city, n, "all")]))
    for n in names:
        a = np.array(res[(city, n, "all")]).reshape(8, 6).mean(1)
        print(f"{n:24s} AP {a.mean():.3f} (sd seeds {a.std(ddof=1):.3f})  glob {np.mean(res[(city,n,'glob')]):.3f}  loc {np.mean(res[(city,n,'loc')]):.3f}")
