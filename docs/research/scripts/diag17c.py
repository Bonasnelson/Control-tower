"""Post-hoc fixes on saved models: zero embedding rows of values seen < k times before E_e; temperature T on categorical heads."""
import sys, numpy as np, torch
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT/'src'))
from sklearn.metrics import average_precision_score as ap
from controltower.data.payments import load_or_prepare, load_yaml
from controltower.training.loop import build_model, score_records
city = sys.argv[2]; seeds = [int(s) for s in sys.argv[3].split(',')]; arms = sys.argv[4].split(',')
tcfg = load_yaml(ROOT/'configs'/'train.yaml')['masked']
torch.set_num_threads(4)
settings = [(0, 1.0), (1, 1.0), (5, 1.0), (20, 1.0), (0, 2.0), (0, 4.0), (5, 2.0), (20, 3.0)]
for a in arms:
    agg = {s: [] for s in settings}
    for seed in seeds:
        data = load_or_prepare(city, ROOT, seed=seed, label_free=True)
        z = np.load(ROOT/'results'/'clean_test'/'scores'/f'{city}_{a}_s{seed}.npz')
        # E1 approximated by every record that is in no scored experience (E1 + canary/unused records)
        scored = np.concatenate([z[f'E{e}_idx'] for e in range(2, 11)])
        hist_idx = np.setdiff1d(np.arange(len(data.group)), scored)
        hist_idx = hist_idx[data.group[hist_idx] < 1000]
        res = {s: [] for s in settings}
        for e in range(5, 11):
            prev = np.concatenate([hist_idx] + [z[f'E{k}_idx'] for k in range(2, e)])
            counts = [np.bincount(data.cat[prev, j], minlength=c) for j, c in enumerate(data.cardinalities)]
            idx = z[f'E{e}_idx']; loc = data.group[idx] == 2000; y = data.group[idx] >= 1000; ml = (~y) | loc
            sd = torch.load(ROOT/'results'/'clean_test'/'versions'/f'{city}_{a}_s{seed}_v{e-1}.pt', map_location='cpu')
            m = build_model('masked', data, tcfg); m.eval()
            for (k, T) in settings:
                sdx = {n: v.clone() for n, v in sd.items()}
                for j in range(len(data.cardinalities)):
                    if k:
                        sdx[f'embeddings.{j}.weight'][torch.as_tensor(counts[j] < k)] = 0.0
                    sdx[f'cat_heads.{j}.weight'] /= T; sdx[f'cat_heads.{j}.bias'] /= T
                m.load_state_dict(sdx); s = score_records(m, data, idx)
                res[(k, T)].append((ap(y, s), ap(loc[ml], s[ml]), ap(data.group[idx][(~loc)] == 1000, s[~loc])))
        for st in settings:
            agg[st].append(np.mean(res[st], 0))
    for st in settings:
        v = np.mean(agg[st], 0)
        print(f'{city} {a:18s} zero_if_count<{st[0]:<3d} T={st[1]}: AUPRC {v[0]:.3f} localAP {v[1]:.3f} globalAP {v[2]:.3f}')
