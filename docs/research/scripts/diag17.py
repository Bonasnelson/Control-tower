import sys, numpy as np
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT/'src')); sys.path.insert(0, str(ROOT/'scripts'))
from sklearn.metrics import average_precision_score as ap
from controltower.data.payments import load_or_prepare, build_experiences, load_yaml
city = sys.argv[2]; seeds = [int(s) for s in sys.argv[3].split(',')]
arms = ['t_periodic','t_replay','t_replay_opt','t_ewc_replay','t_ewc_replay_opt','t_full_ewc','t_ours_v2']
pcfg = load_yaml(ROOT/'configs'/'pipeline.yaml') if (ROOT/'configs'/'pipeline.yaml').exists() else None
res = {a: [] for a in arms}
for seed in seeds:
    data = load_or_prepare(city, ROOT, seed=seed, label_free=True)
    g = data.group
    first = {}
    for a in arms:
        z = np.load(ROOT/'results'/'clean_test'/'scores'/f'{city}_{a}_s{seed}.npz')
        # seen-before set: all records in earlier experiences (E1 = everything not in E2..E10 of this run is unknown, so use E2..)
        seen = [set() for _ in range(data.cat.shape[1])]
        rows = []
        for e in range(2, 11):
            idx, s = z[f'E{e}_idx'], z[f'E{e}_score']
            if e >= 5:
                novel = np.zeros(len(idx), bool)
                for j in range(data.cat.shape[1]):
                    novel |= ~np.isin(data.cat[idx, j], np.fromiter(seen[j], np.int64, len(seen[j])))
                rows.append((idx, s, novel))
            for j in range(data.cat.shape[1]):
                seen[j].update(np.unique(data.cat[idx, j]).tolist())
        idx = np.concatenate([r[0] for r in rows]); s = np.concatenate([r[1] for r in rows]); nov = np.concatenate([r[2] for r in rows])
        y = (g[idx] >= 1000)
        norm = ~y
        loc = g[idx] == 2000
        # per-experience AP of local anomalies vs normals
        aps = []; aps_nn = []
        for (i2, s2, n2) in rows:
            gg = g[i2]; m = (gg < 1000) | (gg == 2000)
            aps.append(ap(gg[m] == 2000, s2[m]))
            m2 = m & ~((gg < 1000) & n2)
            aps_nn.append(ap(gg[m2] == 2000, s2[m2]))
        z_norm = s[norm]
        res[a].append((np.mean(aps), np.mean(aps_nn), norm[nov].mean() if False else nov[norm].mean(),
                       np.median(s[norm & nov]) / np.median(s[norm & ~nov]),
                       np.mean(s[norm & nov] > np.median(s[loc])), np.mean(s[norm & ~nov] > np.median(s[loc]))))
print(city, 'cols: localAP(vs normals) | localAP excl. novel-value normals | share normals w/ novel value | median score ratio novel/non-novel normals | P(novel normal > median local) | P(non-novel normal > median local)')
for a in arms:
    r = np.array(res[a]); print(f'{a:18s}', ' '.join(f'{v:.3f}' for v in r.mean(0)))
