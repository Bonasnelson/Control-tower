import sys, numpy as np
ROOT = sys.argv[1]; sys.path.insert(0, ROOT + "/src")
from controltower.data.payments import load_or_prepare
from sklearn.metrics import average_precision_score as AP
from scipy.stats import norm, rankdata, spearmanr
ARMS = ["t_periodic", "t_full_ewc", "t_chowliu", "t_ewc_replay"]
def load(city, arm, s): return np.load(f"{ROOT}/results/clean_test/scores/{city}_{arm}_s{s}.npz")
def p_(x): return rankdata(-x, method="max") / (len(x) + 1)
def alerts80(y, sc):
    o = np.argsort(-sc); c = np.cumsum(y[o]); k = np.searchsorted(c, np.ceil(0.8 * y.sum())) + 1; return k
def topk_agree(P, arms, q=0.02):
    # label-free weight: for each detector, overlap of its top-q set with the consensus (Fisher of the others)
    w = {}
    for a in arms:
        others = [b for b in arms if b != a]
        cons = -2 * np.sum([np.log(P[b]) for b in others], 0)
        k = int(q * len(cons)); ta = set(np.argsort(P[a])[:k]); tc = set(np.argsort(-cons)[:k])
        w[a] = len(ta & tc) / k
    return w
res = {}
for city in ["philadelphia", "chicago"]:
    for s in range(10, 18):
        g = np.asarray(load_or_prepare(city, ROOT, seed=s, label_free=True).group)
        F = {a: load(city, a, s) for a in ARMS}
        for e in range(5, 11):
            idx = F["t_periodic"][f"E{e}_idx"]; gg = g[idx]; y = gg >= 1000
            P = {a: p_(F[a][f"E{e}_score"].astype(float)) for a in ARMS}
            c = {}
            c["periodic"] = -P["t_periodic"]; c["F"] = -P["t_full_ewc"]
            c["fisher(per,F)"] = -np.sum([np.log(P[a]) for a in ["t_periodic","t_full_ewc"]], 0)
            c["fisher(per,F,CL)"] = -np.sum([np.log(P[a]) for a in ["t_periodic","t_full_ewc","t_chowliu"]], 0)
            c["fisher(per,F,ER)"] = -np.sum([np.log(P[a]) for a in ["t_periodic","t_full_ewc","t_ewc_replay"]], 0)
            a3 = ["t_periodic","t_full_ewc","t_chowliu"]
            w = topk_agree(P, a3); res.setdefault((city, "w_CL"), []).append(w["t_chowliu"]); res.setdefault((city, "w_per"), []).append(w["t_periodic"])
            c["wfisher_agree(per,F,CL)"] = -np.sum([w[a] * np.log(P[a]) for a in a3], 0)
            a4 = ARMS; w4 = topk_agree(P, a4)
            c["wfisher_agree(all4)"] = -np.sum([w4[a] * np.log(P[a]) for a in a4], 0)
            for n, sc in c.items():
                res.setdefault((city, n, "ap"), []).append(AP(y, sc))
                res.setdefault((city, n, "al"), []).append(alerts80(y, sc))
            # complementarity: Spearman between periodic and F on anomalies
            res.setdefault((city, "rho_anom"), []).append(spearmanr(P["t_periodic"][y], P["t_full_ewc"][y])[0])
            res.setdefault((city, "rho_norm"), []).append(spearmanr(P["t_periodic"][~y], P["t_full_ewc"][~y])[0])
for city in ["philadelphia", "chicago"]:
    print("==", city, "rho(per,F) normals %.2f anomalies %.2f" % (np.mean(res[(city,"rho_norm")]), np.nanmean(res[(city,"rho_anom")])),
          "agree-weight CL %.2f per %.2f" % (np.mean(res[(city,"w_CL")]), np.mean(res[(city,"w_per")])))
    for n in sorted({k[1] for k in res if k[0]==city and len(k)==3}):
        print(f"{n:26s} AP {np.mean(res[(city,n,'ap')]):.3f}  alerts@80%recall {np.mean(res[(city,n,'al')]):.0f}")
