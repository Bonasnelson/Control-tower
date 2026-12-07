"""Counterfactual on saved O1 models: zero the embedding rows that never moved from their init, rescore E5-E10."""
import sys, numpy as np, torch
from pathlib import Path
ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT/'src'))
from sklearn.metrics import average_precision_score as ap
from controltower.data.payments import load_or_prepare, load_yaml
from controltower.training.loop import build_model, set_seed, score_records
city = sys.argv[2]; seeds = [int(s) for s in sys.argv[3].split(',')]; arms = sys.argv[4].split(',')
tcfg = load_yaml(ROOT/'configs'/'train.yaml')['masked']
torch.set_num_threads(4)
for a in arms:
    out = []
    for seed in seeds:
        data = load_or_prepare(city, ROOT, seed=seed, label_free=True)
        set_seed(seed); init = build_model('masked', data, tcfg).state_dict()
        z = np.load(ROOT/'results'/'clean_test'/'scores'/f'{city}_{a}_s{seed}.npz')
        r = {k: [] for k in ('orig', 'npz', 'zero', 'mask', 'loc_o', 'loc_z', 'loc_m', 'unseen_frac')}
        for e in range(5, 11):
            idx = z[f'E{e}_idx']; y = data.group[idx] >= 1000; loc = data.group[idx] == 2000
            sd = torch.load(ROOT/'results'/'clean_test'/'versions'/f'{city}_{a}_s{seed}_v{e-1}.pt', map_location='cpu')
            m = build_model('masked', data, tcfg); m.load_state_dict(sd); m.eval()
            s0 = score_records(m, data, idx)
            un = []
            sdz = {k: v.clone() for k, v in sd.items()}; sdm = {k: v.clone() for k, v in sd.items()}
            for j in range(len(data.cardinalities)):
                k = f'embeddings.{j}.weight'
                same = (sd[k] == init[k]).all(1)
                un.append(same.float().mean().item())
                sdz[k][same] = 0.0
                sdm[k][same] = sd['mask_token'][j]   # alternative: unseen value -> its field's [MASK] vector
            m.load_state_dict(sdz); s1 = score_records(m, data, idx)
            m.load_state_dict(sdm); s2 = score_records(m, data, idx)
            ml = (~y) | loc
            r['orig'].append(ap(y, s0)); r['npz'].append(ap(y, z[f'E{e}_score'])); r['zero'].append(ap(y, s1)); r['mask'].append(ap(y, s2))
            r['loc_o'].append(ap(loc[ml], s0[ml])); r['loc_z'].append(ap(loc[ml], s1[ml])); r['loc_m'].append(ap(loc[ml], s2[ml]))
            r['unseen_frac'].append(np.mean(un))
        out.append({k: np.mean(v) for k, v in r.items()})
    print(city, a, {k: round(float(np.mean([o[k] for o in out])), 3) for k in out[0]})
