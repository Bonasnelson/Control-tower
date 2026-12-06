"""M4: reason codes and simulated analyst feedback.

After the model has scored experience ``E_e`` (predict-then-learn), the top ``budget`` share of the
records become alerts. Each alert gets its top-``k`` reason codes, the fields with the highest
surprisal (:func:`controltower.metrics.reason_codes`). A simulated analyst then gives a verdict from
the evaluation labels: ``1`` fraud (injected anomaly or Elliptic illicit), ``0`` normal, or ``-1``
unknown (no verdict; Elliptic's unlabelled transactions). Verdicts arrive after the experience has
been scored, so they act from the next experience on (delayed labels).

Confirmed-normal alerts (false alerts) are used in two ways:

* **replay**: ``replay_indices()`` returns them, so ``combine_hooks`` adds them to the training data
  of later experiences next to the replay buffer (at most ``max_normals``, newest first);
* **re-ranking**: a later record whose latent code lies within ``eps`` of a confirmed-normal record
  has its score multiplied by ``1 - gamma``:
  ``s'(r) = s(r) * (1 - gamma * 1[min_n ||z(r) - z(n)|| <= eps])``.
  ``eps`` is the ``eps_q`` quantile (default 1%) of the distances between random pairs of the records
  being scored. So "near" means closer than 99% of random pairs, a near-duplicate of a dismissed alert.

A *repeat false alert* is a false alert in ``E_e`` that is near (within ``eps``) a record the analyst
already confirmed as normal. The re-ranking aims to remove these.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from controltower.data.payments import TabularData
from controltower.metrics import reason_codes
from controltower.training.loop import score_records
from controltower.training.strategies import embed


@dataclass
class FeedbackConfig:
    budget: float = 0.01      # share of the scored records that become alerts
    gamma: float = 0.5        # score discount near a confirmed-normal record
    eps_q: float = 0.01       # eps = this quantile of random-pair latent distances
    k: int = 3                # reason codes per alert
    max_normals: int = 2000   # confirmed normals kept for replay / re-ranking
    n_pairs: int = 2000       # random pairs used to set eps
    rerank: str = "eps_ball"  # eps_ball (Week 3-4) | reason_code (clean test F1) | none

    @classmethod
    def from_dict(cls, d: dict | None) -> "FeedbackConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def field_names(data: TabularData) -> list[str]:
    return list(data.cat_names) + list(data.num_names)


def alert_indices(scores: np.ndarray, budget: float) -> np.ndarray:
    """Positions of the top ``budget`` share of ``scores`` (at least one), highest first."""
    k = max(1, int(np.ceil(budget * len(scores))))
    return np.argsort(-scores, kind="stable")[:k]


class AnalystFeedback:
    """Simulated analyst loop. ``labels``: (n,) over all records, 1 fraud / 0 normal / -1 unknown."""

    def __init__(self, data: TabularData, labels: np.ndarray, cfg: FeedbackConfig | dict | None = None,
                 seed: int = 0, device="cpu"):
        self.data, self.labels, self.device = data, np.asarray(labels), device
        self.cfg = cfg if isinstance(cfg, FeedbackConfig) else FeedbackConfig.from_dict(cfg)
        self.rng = np.random.default_rng(seed)
        self.confirmed_normal = np.empty(0, dtype=np.int64)
        self.confirmed_keys: set[frozenset] = set()  # reason-code keys of confirmed-normal alerts (F1)
        self.n_verdicts = 0
        if self.cfg.rerank not in ("eps_ball", "reason_code", "none"):
            raise ValueError(f"feedback.rerank must be eps_ball, reason_code or none, got {self.cfg.rerank!r}")

    def _keys(self, rows: np.ndarray, per_field: np.ndarray) -> list[frozenset]:
        """Reason-code key of each record: its ``k`` highest-surprisal fields with their exact values."""
        n_cat = self.data.cat.shape[1]
        top = np.argsort(-per_field, axis=1, kind="stable")[:, : self.cfg.k]
        out = []
        for r, fields in zip(rows, top):
            out.append(frozenset((int(j), int(self.data.cat[r, j]) if j < n_cat
                                  else float(self.data.num[r, j - n_cat])) for j in fields))
        return out

    # ------------------------------------------------------------------ replay hook
    def replay_indices(self) -> np.ndarray:
        return self.confirmed_normal[-self.cfg.max_normals:]

    # ------------------------------------------------------------------ re-ranking
    def _near_confirmed(self, model: torch.nn.Module, idx: np.ndarray) -> tuple[np.ndarray, float]:
        """Boolean mask over ``idx``: latent code within ``eps`` of a confirmed-normal record."""
        if len(self.confirmed_normal) == 0 or len(idx) < 2:
            return np.zeros(len(idx), dtype=bool), float("nan")
        z = embed(model, self.data, idx)
        zn = embed(model, self.data, self.replay_indices())
        a, b = self.rng.integers(len(z), size=(2, self.cfg.n_pairs))
        eps = float(np.quantile(np.linalg.norm(z[a] - z[b], axis=1), self.cfg.eps_q))
        d, _ = NearestNeighbors(n_neighbors=1).fit(zn).kneighbors(z)
        return d[:, 0] <= eps, eps

    def rerank(self, model: torch.nn.Module, idx: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, dict]:
        """Discounted scores ``s'`` for the records ``idx`` and statistics on the discount.

        ``eps_ball``: discount within ``eps`` of a confirmed normal in latent space (Week 3-4).
        ``reason_code``: discount only an exact match of the top-``k`` reason-code fields and values of a
        confirmed-normal alert, so a value never confirmed as normal is never discounted. ``none``: no discount."""
        idx = np.asarray(idx)
        if self.cfg.rerank == "eps_ball":
            near, eps = self._near_confirmed(model, idx)
        elif self.cfg.rerank == "reason_code" and self.confirmed_keys:
            pf = score_records(model, self.data, idx, device=self.device, per_field=True)
            near, eps = np.array([key in self.confirmed_keys for key in self._keys(idx, pf)]), float("nan")
        else:
            near, eps = np.zeros(len(idx), dtype=bool), float("nan")
        s = np.asarray(scores, dtype=np.float64)
        out = np.where(near, s * (1.0 - self.cfg.gamma), s)
        return out, {"eps": eps, "n_near_confirmed": int(near.sum()), "_near": near}

    # ------------------------------------------------------------------ review
    def review(self, model: torch.nn.Module, idx: np.ndarray, scores: np.ndarray,
               near: np.ndarray | None = None, n_reasons_kept: int = 20) -> dict:
        """Alerts = top ``budget`` of ``scores`` over ``idx``. Records verdicts and reason codes, adds
        confirmed normals to the memory, and returns counts for the run log. ``near``: optional mask
        from :meth:`rerank` (computed *before* this review's verdicts) used to count repeat false alerts."""
        idx = np.asarray(idx, dtype=np.int64)
        pos = alert_indices(np.asarray(scores), self.cfg.budget)
        alerts = idx[pos]
        verdict = self.labels[alerts]
        per_field = score_records(model, self.data, alerts, device=self.device, per_field=True)
        reasons = reason_codes(per_field, field_names(self.data), self.cfg.k)
        normal = alerts[verdict == 0]
        if self.cfg.rerank == "reason_code":
            self.confirmed_keys.update(k for k, v in zip(self._keys(alerts, per_field), verdict) if v == 0)
        self.confirmed_normal = np.concatenate([self.confirmed_normal, normal[~np.isin(normal, self.confirmed_normal)]])
        self.n_verdicts += int((verdict >= 0).sum())
        out = {"n_alerts": int(len(alerts)), "n_alert_fraud": int((verdict == 1).sum()),
               "n_false_alerts": int((verdict == 0).sum()), "n_alert_unknown": int((verdict < 0).sum()),
               "labels_used_total": self.n_verdicts, "n_confirmed_normal": int(len(self.confirmed_normal))}
        if near is not None:
            out["n_repeat_false_alerts"] = int((near[pos] & (verdict == 0)).sum())
        out["alerts"] = [{"row": int(r), "verdict": int(v), "reasons": rs}
                         for r, v, rs in zip(alerts[:n_reasons_kept], verdict[:n_reasons_kept], reasons)]
        return out
