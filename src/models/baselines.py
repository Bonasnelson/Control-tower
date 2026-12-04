from __future__ import annotations

import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from src.scoring.anomaly_scores import (
    element_bce,
    fuse_scores,
    latent_distance_score,
    reconstruction_score,
    surprisal_score,
)

class Autoencoder(nn.Module):
    def __init__(
        self,
        x_size: int,
        z_size: int = 2,
        alpha: float = 0.4,
        hidden_units: Sequence[int] = (128, 64, 32, 16, 8, 4),
    ) -> None:
        super().__init__()
        enc_layers: List[nn.Module] = []
        prev = x_size

        for unit in hidden_units:
            enc_layers.extend([nn.Linear(prev, unit), nn.LeakyReLU(alpha)])
            prev = unit

        enc_layers.extend([nn.Linear(prev, z_size), nn.Tanh()])
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers: List[nn.Module] = []
        prev = z_size

        for unit in reversed(hidden_units):
            dec_layers.extend([nn.Linear(prev, unit), nn.LeakyReLU(alpha)])
            prev = unit
            
        dec_layers.append(nn.Linear(prev, x_size))
        self.decoder = nn.Sequential(*dec_layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward(x))

def train_autoencoder(
    model: Autoencoder,
    X: np.ndarray,
    *,
    n_epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    patience: int = 10,
    delta: float = 1e-4,
    device: str = 'cpu',
    seed: int = 0,
) -> Autoencoder:
    if len(X) == 0:
        return model
    
    torch.manual_seed(seed)
    model = model.to(device)

    t_x = torch.tensor(np.clip(np.asarray(X, dtype=np.float32), 0.0, 1.0), dtype=torch.float32)
    dl = DataLoader(TensorDataset(t_x), batch_size=min(batch_size, len(t_x)), shuffle=True)

    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_loss = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    stale = 0

    for _ in range(n_epochs):
        model.train()
        total_loss = 0.0
        n_seen = 0
        for (xb,) in dl:
            xb = xb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), xb)
            loss.backward()
            opt.step()
            bs = xb.size(0)
            total_loss += float(loss.item()) * bs
            n_seen += bs

        epoch_loss = total_loss / max(n_seen, 1)
        if best_loss - epoch_loss > delta:
            best_loss = epoch_loss
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)

    return model

@torch.no_grad()
def infer_autoencoder(
    model: Autoencoder,
    X: np.ndarray,
    *,
    batch_size: int = 256,
    device: str = 'cpu',
) -> Tuple[np.ndarray, np.ndarray]:
    if len(X) == 0:
        dim = int(X.shape[1]) if X.ndim == 2 else 0
        return np.empty((0, dim), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    
    model.eval()
    model = model.to(device)

    t_x = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
    dl = DataLoader(TensorDataset(t_x), batch_size=batch_size, shuffle=False)
    recons, latents = [], []

    for (xb,) in dl:
        xb = xb.to(device)
        z = model.encode(xb)
        xh = torch.sigmoid(model.decoder(z))
        recons.append(xh.cpu().numpy())
        latents.append(z.cpu().numpy())

    return np.vstack(recons).astype(np.float32), np.vstack(latents).astype(np.float32)

def fit_reference_stats(
    model: Autoencoder,
    X_ref: np.ndarray,
    *,
    field_slices: Optional[Sequence[slice]] = None,
    device: str = 'cpu',
) -> Dict[str, np.ndarray]:
    x_clip = np.clip(np.asarray(X_ref, dtype=np.float32), 0.0, 1.0)
    x_hat, z = infer_autoencoder(model, x_clip, device=device)
    err = element_bce(x_clip, x_hat)

    if field_slices is not None:
        err = np.stack([err[:, sl].sum(axis=1) for sl in field_slices], axis=1)

    return {
        'err_mean': err.mean(axis=0).astype(np.float32),
        'err_std': err.std(axis=0).astype(np.float32),
        'latent_mean': z.mean(axis=0).astype(np.float32),
    }

def score_autoencoder(
    model: Autoencoder,
    X: np.ndarray,
    *,
    mode: str = 'recon',
    ref_stats: Optional[Dict[str, np.ndarray]] = None,
    calibrate: Optional[str] = 'zscore',
    field_slices: Optional[Sequence[slice]] = None,
    device: str = 'cpu',
) -> Dict[str, np.ndarray]:
    x_clip = np.clip(np.asarray(X, dtype=np.float32), 0.0, 1.0)
    x_hat, z = infer_autoencoder(model, x_clip, device=device)
    elem = element_bce(x_clip, x_hat)
    recon = reconstruction_score(x_clip, x_hat)

    ref_mean = ref_stats['err_mean'] if ref_stats else None
    ref_std = ref_stats['err_std'] if ref_stats else None
    lat_mean = ref_stats['latent_mean'] if ref_stats else z.mean(axis=0)

    if mode == 'recon':
        scores = recon
    elif mode == 'surprisal':
        scores = surprisal_score(x_clip, x_hat, ref_mean, ref_std, field_slices=field_slices, reduce='mean')
    elif mode == 'latent':
        scores = latent_distance_score(z, lat_mean)
    elif mode == 'fused':
        lat = latent_distance_score(z, lat_mean)
        if calibrate in (None, 'none'):
            scores = (recon + lat).astype(np.float32)
        else:
            scores = fuse_scores({'recon': recon, 'latent': lat}, method=calibrate)
    else:
        raise ValueError(f'Unknown scoring mode: {mode}')

    return {'scores': scores, 'x_hat': x_hat, 'z': z, 'elem_bce': elem}

def _ae_step(
    X_train: np.ndarray,
    X_test: np.ndarray,
    exp_id: int,
    *,
    model: Optional[Autoencoder] = None,
    retrain: bool = True,
    seed: int = 0,
    n_epochs: int = 50,
    batch_size: int = 128,
    lr: float = 1e-3,
    mode: str = 'recon',
    calibrate: Optional[str] = 'zscore',
    field_slices: Optional[Sequence[slice]] = None,
    device: str = 'cpu',
) -> Dict[str, Any]:
    if model is None or retrain:
        torch.manual_seed(seed + exp_id)
        model = Autoencoder(X_train.shape[1])
        model = train_autoencoder(
            model, X_train, n_epochs=n_epochs, batch_size=batch_size, lr=lr, device=device, seed=seed + exp_id
        )

    ref_stats = fit_reference_stats(model, X_train, field_slices=field_slices, device=device)
    out = score_autoencoder(
        model, X_test, mode=mode, ref_stats=ref_stats, calibrate=calibrate,
        field_slices=field_slices, device=device,
    )

    out.update({'exp_id': exp_id, 'model': model, 'ref_stats': ref_stats})

    return out

StepCallback = Optional[Callable[[int, Any, Dict[str, Any]], None]]

def run_sel(exps: Sequence[Any], *, on_step: StepCallback = None, **kwargs: Any) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for i, exp in enumerate(exps):
        res = _ae_step(exp.X_train, exp.X_test, exp.exp_id, **kwargs)
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)
    return results

def run_jel(exps: Sequence[Any], *, on_step: StepCallback = None, **kwargs: Any) -> List[Dict[str, Any]]:
    seen: List[np.ndarray] = []
    results: List[Dict[str, Any]] = []

    for i, exp in enumerate(exps):
        if len(exp.X_train) > 0:
            seen.append(exp.X_train)
        joint_x = np.vstack(seen)
        res = _ae_step(joint_x, exp.X_test, exp.exp_id, **kwargs)
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)

    return results

def run_sliding_window(
    exps: Sequence[Any],
    *,
    window_size: int = 3,
    on_step: StepCallback = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    seen: List[np.ndarray] = []
    results: List[Dict[str, Any]] = []

    for i, exp in enumerate(exps):
        if len(exp.X_train) > 0:
            seen.append(exp.X_train)
        win_x = np.vstack(seen[-window_size:])
        res = _ae_step(win_x, exp.X_test, exp.exp_id, **kwargs)
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)

    return results

def run_quarterly_retrain(
    exps: Sequence[Any],
    *,
    retrain_every: int = 3,
    on_step: StepCallback = None,
    **kwargs: Any,
) -> List[Dict[str, Any]]:
    seen: List[np.ndarray] = []
    results: List[Dict[str, Any]] = []
    model: Optional[Autoencoder] = None

    for i, exp in enumerate(exps):
        if len(exp.X_train) > 0:
            seen.append(exp.X_train)
        retrain = (i % retrain_every == 0) or (model is None)
        ref_x = np.vstack(seen[-retrain_every:])
        res = _ae_step(ref_x, exp.X_test, exp.exp_id, model=model, retrain=retrain, **kwargs)
        model = res['model']
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)

    return results

def run_isolation_forest(
    exps: Sequence[Any],
    *,
    seed: int = 0,
    n_estimators: int = 100,
    contamination: Any = 'auto',
    on_step: StepCallback = None,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    for i, exp in enumerate(exps):
        clf = IsolationForest(n_estimators=n_estimators, contamination=contamination, random_state=seed + i)
        clf.fit(exp.X_train)
        scores = (-clf.score_samples(exp.X_test)).astype(np.float32)
        res = {'exp_id': exp.exp_id, 'scores': scores, 'model': clf, 'elem_bce': None}
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)

    return results

def run_xgboost(
    exps: Sequence[Any],
    *,
    seed: int = 0,
    n_estimators: int = 50,
    max_depth: int = 4,
    lr: float = 0.1,
    on_step: StepCallback = None,
) -> List[Dict[str, Any]]:
    seen_x: List[np.ndarray] = []
    seen_y: List[np.ndarray] = []
    results: List[Dict[str, Any]] = []

    for i, exp in enumerate(exps):
        labeled = (exp.y_train == 0) | (exp.y_train == 1)

        if np.any(labeled):
            seen_x.append(exp.X_train[labeled])
            seen_y.append(exp.y_train[labeled])
        if not seen_x:
            scores = np.zeros(len(exp.X_test), dtype=np.float32)
            res = {'exp_id': exp.exp_id, 'scores': scores, 'model': None, 'elem_bce': None}
            results.append(res)
            if on_step is not None:
                on_step(i, exp, res)
            continue

        X_tr = np.vstack(seen_x)
        y_tr = np.concatenate(seen_y)

        if len(np.unique(y_tr)) < 2:
            scores = np.full(len(exp.X_test), float(y_tr[0]), dtype=np.float32)
            res = {'exp_id': exp.exp_id, 'scores': scores, 'model': None, 'elem_bce': None}
            results.append(res)
            if on_step is not None:
                on_step(i, exp, res)
            continue

        clf = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=lr,
            eval_metric='logloss',
            random_state=seed + i,
            n_jobs=1,
        )
        clf.fit(X_tr, y_tr)

        scores = clf.predict_proba(exp.X_test)[:, 1].astype(np.float32)
        res = {'exp_id': exp.exp_id, 'scores': scores, 'model': clf, 'elem_bce': None}
        results.append(res)
        if on_step is not None:
            on_step(i, exp, res)

    return results