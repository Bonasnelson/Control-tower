from __future__ import annotations

import numpy as np
import pytest
import torch

from src.scoring.anomaly_scores import (
    element_bce,
    fuse_scores,
    latent_distance_score,
    reconstruction_score,
    surprisal_score,
)

def test_bce_reconstruction_score() -> None:
    x = torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    x_hat = torch.tensor([[0.01, 0.99, 0.01], [0.25, 0.75, 0.25], [0.9, 0.1, 0.9]])

    elem = element_bce(x, x_hat)
    scores_t = reconstruction_score(x, x_hat)
    scores_np = reconstruction_score(x.numpy(), x_hat.numpy())

    assert elem.shape == (3, 3) and elem.dtype == np.float32
    assert scores_t.shape == (3,) and scores_t.dtype == np.float32
    assert np.allclose(scores_t, elem.sum(axis=1))
    assert np.allclose(scores_t, scores_np)
    assert scores_t[0] < scores_t[1] < scores_t[2]

def test_surprisal_score() -> None:
    x = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0], [1.0, 0.0, 0.0, 1.0]])
    x_hat = torch.tensor(
        [
            [0.98, 0.02, 0.02, 0.98],
            [0.95, 0.05, 0.30, 0.70],
            [0.98, 0.02, 0.90, 0.10],
        ]
    )
    slices = [slice(0, 2), slice(2, 4)]
    ref_mean = torch.tensor([0.05, 0.05])
    ref_std = torch.tensor([0.05, 0.05])

    field_s = surprisal_score(x, x_hat, ref_mean, ref_std, field_slices=slices, reduce=None)
    sample_s = surprisal_score(x, x_hat, ref_mean, ref_std, field_slices=slices, reduce='mean')

    assert field_s.shape == (3, 2)
    assert sample_s.shape == (3,) and sample_s.dtype == np.float32
    assert int(np.argmax(field_s[2])) == 1
    assert sample_s[0] < sample_s[1] < sample_s[2]

def test_latent_distance_score() -> None:
    centroid = torch.zeros(4)
    z = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 3.0, 4.0, 0.0],
        ]
    )
    dists = latent_distance_score(z, centroid)
    assert dists.shape == (3,) and dists.dtype == np.float32
    assert np.allclose(dists, [0.0, 1.0, 5.0])

    mahal = latent_distance_score(z, centroid, ref_cov_inv=torch.eye(4) * 4.0)
    assert np.allclose(mahal, [0.0, 2.0, 10.0])

@pytest.mark.parametrize('method', ['zscore', 'minmax', 'rank'])
def test_fuse_scores(method: str) -> None:
    recon = torch.tensor([0.1, 0.5, 2.0, 8.0])
    latent = torch.tensor([0.2, 1.0, 3.0, 6.0])

    fused = fuse_scores({'recon': recon, 'latent': latent}, method=method)
    assert fused.shape == (4,) and fused.dtype == np.float32
    assert np.all(np.diff(fused) > 0)

    weighted = fuse_scores({'recon': recon, 'latent': latent}, weights={'recon': 1.0, 'latent': 0.0}, method=method)
    recon_only = fuse_scores({'recon': recon}, weights={'recon': 1.0}, method=method)
    assert np.allclose(weighted, recon_only)