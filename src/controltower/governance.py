"""M5: canary test, model versions and rollback.

A frozen **canary set** of known-good and known-bad records is built before training and never
trained on (:func:`build_canary`):

* known-good: ``n_good`` records sampled from the normal records of the first experience (removed
  from that experience);
* known-bad: known-fraud records (label 1) that no experience uses (the injected-anomaly pool
  records left over by the scenario), or, if there are none (Elliptic), up to ``max_bad`` fraud
  records of the first experience, removed from it.

After every update :class:`CanaryGovernor` scores the canary set with the field surprisal and computes
the canary recall ``R_c`` (share of known-bad records above a threshold ``t``) and the false-positive
rate on known-good records. The threshold is

* ``calibrate=True`` (default): the ``q`` quantile (0.99) of the current model's scores on the
  known-good records, recomputed for every model version;
* ``calibrate=False`` (ablation 7, off): fixed at that quantile under the first model and reused.

Rule: the update to version ``e`` is accepted if ``R_c(theta_e) >= R_c(theta_acc) - delta``, where
``theta_acc`` is the last accepted version; otherwise the model weights are restored to ``theta_acc``
(rollback). Only the weights are restored: the replay buffer and EWC statistics keep what they learned
from the rejected experience (documented limitation). Every decision is appended to an audit log
whose fields follow the E-23 lifecycle stages (data, model version, validation, decision, monitoring).
"""
from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from controltower.data.payments import TabularData
from controltower.training.loop import score_records


@dataclass
class CanaryConfig:
    n_good: int = 500
    max_bad: int = 100
    q: float = 0.99          # threshold quantile on known-good scores
    delta: float = 0.05      # tolerated drop in canary recall
    calibrate: bool = True   # ablation 7: recompute the threshold for every version
    enabled: bool = True     # ablation 8: off = always accept (still logged)

    @classmethod
    def from_dict(cls, d: dict | None) -> "CanaryConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def build_canary(experiences: list[np.ndarray], labels: np.ndarray, n_good: int = 500, max_bad: int = 100,
                 rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], str]:
    """Returns ``(good, bad, experiences without the canary records, source of the bad records)``."""
    rng = rng or np.random.default_rng(0)
    labels = np.asarray(labels)
    exps = [np.asarray(e, dtype=np.int64) for e in experiences]
    used = np.concatenate(exps)
    first = exps[0]
    normal_first = first[labels[first] == 0]
    good = np.sort(rng.choice(normal_first, min(n_good, len(normal_first)), replace=False))
    unused_bad = np.setdiff1d(np.flatnonzero(labels == 1), used)
    if len(unused_bad):
        bad = np.sort(rng.choice(unused_bad, min(max_bad, len(unused_bad)), replace=False))
        source = "unused known-fraud records"
    else:
        bad_first = first[labels[first] == 1]
        bad = np.sort(rng.choice(bad_first, min(max_bad, len(bad_first)), replace=False))
        source = "known-fraud records of E1 (held out)"
    held = np.concatenate([good, bad])
    exps[0] = first[~np.isin(first, held)]
    return good, bad, exps, source


class CanaryGovernor:
    def __init__(self, data: TabularData, good: np.ndarray, bad: np.ndarray,
                 cfg: CanaryConfig | dict | None = None, version_dir: str | Path | None = None,
                 run_id: str = "run", device="cpu"):
        if len(good) == 0 or len(bad) == 0:
            raise ValueError("the canary set needs known-good and known-bad records")
        self.data, self.good, self.bad, self.device = data, np.asarray(good), np.asarray(bad), device
        self.cfg = cfg if isinstance(cfg, CanaryConfig) else CanaryConfig.from_dict(cfg)
        self.version_dir = Path(version_dir) if version_dir else None
        self.run_id = run_id
        self.fixed_threshold: float | None = None
        self.accepted_state: dict | None = None
        self.accepted_recall: float | None = None
        self.accepted_version: str | None = None
        self.optimizer: torch.optim.Optimizer | None = None  # O1: restored with the weights on a rollback
        self.accepted_opt_state: dict | None = None
        self.log: list[dict] = []

    def evaluate(self, model: torch.nn.Module) -> dict:
        sg = score_records(model, self.data, self.good, device=self.device)
        sb = score_records(model, self.data, self.bad, device=self.device)
        t = float(np.quantile(sg, self.cfg.q))
        if not self.cfg.calibrate:
            if self.fixed_threshold is None:
                self.fixed_threshold = t
            t = self.fixed_threshold
        return {"canary_recall": float((sb > t).mean()), "canary_fpr": float((sg > t).mean()), "threshold": t}

    def commit(self, model: torch.nn.Module, experience: int, extra: dict | None = None) -> dict:
        """Check the model after training on ``experience`` (1-based); accept or roll back in place."""
        version = f"{self.run_id}_v{experience}"
        m = self.evaluate(model)
        prev = self.accepted_recall
        degraded = prev is not None and m["canary_recall"] < prev - self.cfg.delta
        if degraded and self.cfg.enabled:
            model.load_state_dict(self.accepted_state)
            if self.optimizer is not None and self.accepted_opt_state is not None:
                self.optimizer.load_state_dict(self.accepted_opt_state)
            decision, restored = "rolled_back", self.accepted_version
            after = self.evaluate(model)
        else:
            decision, restored, after = "accepted", None, m
            self.accepted_state = copy.deepcopy(model.state_dict())
            if self.optimizer is not None:
                self.accepted_opt_state = copy.deepcopy(self.optimizer.state_dict())
            self.accepted_recall, self.accepted_version = m["canary_recall"], version
            if self.version_dir is not None:
                self.version_dir.mkdir(parents=True, exist_ok=True)
                torch.save(self.accepted_state, self.version_dir / f"{version}.pt")
        entry = {
            "run": self.run_id, "version": version, "experience": experience,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "data": {"canary_good": int(len(self.good)), "canary_bad": int(len(self.bad))},
            "validation": {**m, "reference_recall": prev, "delta": self.cfg.delta,
                           "calibrated_threshold": self.cfg.calibrate},
            "decision": decision, "degraded": bool(degraded), "rollback_enabled": self.cfg.enabled,
            "restored_version": restored, "monitoring": extra or {},
            "canary_recall_after": after["canary_recall"],
        }
        self.log.append(entry)
        return entry

    def write_log(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.log, indent=1), encoding="utf-8")
