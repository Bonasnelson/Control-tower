"""M3: drift gate, which separates a broad regime change from a narrow set of anomalies.

The stream is predict-then-learn. Before the model trains on experience ``E_e``, :class:`DriftGate`
compares ``E_e`` with a reference set ``R`` (the replay buffer, or a sample of the previous experience)
and decides which records of ``E_e`` the model may learn from. Design note: ``docs/design/drift_gate.md``.

Statistics:

* ``mmd2`` / ``p_value``: unbiased MMD^2 with an RBF kernel (median-heuristic bandwidth) between the
  latent codes of ``R`` and ``E_e`` (each subsampled to ``n_mmd``), with a permutation test.
* ``adwin_cut``: ADWIN (Bifet & Gavalda, 2007; variance-based bound) on the stream of chunk means of
  the field surprisal: the chunks of ``R`` first, then those of ``E_e``. True if a cut is detected
  while ``E_e`` is being added.
* ``breadth``: share of ``E_e`` with surprisal above ``tau``, the ``q`` quantile (0.99) of the
  surprisal on ``R``.

Decision (``alpha`` = 0.01, ``beta`` = 0.05):

=======================================  ==================  ====================================
condition                                decision            training set
=======================================  ==================  ====================================
first experience (no reference)          ``first``           all of ``E_e``
no shift (p >= alpha, no ADWIN cut)      ``stable``          all of ``E_e``
shift and breadth >= beta                ``regime_change``   all if the analyst confirms, else
                                                             ``E_e`` without records above tau
shift and breadth < beta                 ``anomaly``         ``E_e`` without records above tau
=======================================  ==================  ====================================

The simulated analyst confirms a regime change when known fraud (``labels == 1``: injected anomalies
or Elliptic illicit) makes up less than ``confirm_max_fraud`` of the records above ``tau``. Labels are
used only for this simulated confirmation and for reporting; the statistics never see them.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np
import torch

from controltower.data.payments import TabularData
from controltower.training.loop import TrainHooks, score_records
from controltower.training.strategies import embed

DECISIONS = ("first", "stable", "regime_change", "anomaly")


@dataclass
class GateConfig:
    alpha: float = 0.01            # MMD permutation-test level
    beta: float = 0.05             # breadth threshold: broad (regime change) vs narrow (anomaly)
    q: float = 0.99                # tau = q quantile of the reference surprisal
    n_mmd: int = 1000              # records per side for the MMD test
    n_perm: int = 200              # permutations
    chunk: int = 250               # records per ADWIN chunk
    delta: float = 0.002           # ADWIN confidence
    ref_size: int = 2000           # reference sample kept when no replay buffer is given
    confirm_max_fraud: float = 0.5  # analyst confirms if known fraud above tau is below this share

    @classmethod
    def from_dict(cls, d: dict | None) -> "GateConfig":
        d = d or {}
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class GateReport:
    experience: int                # 1-based
    decision: str
    confirmed: bool | None
    mmd2: float
    p_value: float
    adwin_cut: bool
    breadth: float
    tau: float
    n_new: int
    n_excluded: int
    n_excluded_injected: int
    seconds: float

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- statistics
def mmd_permutation_test(x: np.ndarray, y: np.ndarray, n_perm: int = 200,
                         rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Unbiased MMD^2 between samples ``x`` and ``y`` (rows) with an RBF kernel whose squared
    bandwidth is the median pairwise squared distance; p-value from ``n_perm`` label permutations
    (with the +1 correction). Returns ``(mmd2, p_value)``."""
    rng = rng or np.random.default_rng(0)
    z = np.vstack([x, y]).astype(np.float64)
    nx, n = len(x), len(z)
    if nx < 2 or n - nx < 2:
        raise ValueError("each sample needs at least two rows")
    sq = (z ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None, :] - 2 * z @ z.T, 0.0)
    med = float(np.median(d2[np.triu_indices(n, 1)]))
    K = np.exp(-d2 / max(med, 1e-12))
    np.fill_diagonal(K, 0.0)  # unbiased estimator: drop i == j terms

    def stats(A: np.ndarray) -> np.ndarray:  # A: (n, m) 0/1 membership of the x side
        B = 1.0 - A
        KA = K @ A
        sxx = (A * KA).sum(0)
        sxy = (B * KA).sum(0)
        syy = (B * (K @ B)).sum(0)
        ny = n - nx
        return sxx / (nx * (nx - 1)) + syy / (ny * (ny - 1)) - 2 * sxy / (nx * ny)

    a0 = np.zeros((n, 1))
    a0[:nx] = 1.0
    obs = float(stats(a0)[0])
    A = np.zeros((n, n_perm))
    for k in range(n_perm):
        A[rng.permutation(n)[:nx], k] = 1.0
    null = stats(A)
    p = (1.0 + float((null >= obs).sum())) / (n_perm + 1.0)
    return obs, p


class ADWIN:
    """ADWIN with the variance-based cut of Bifet & Gavalda (2007).

    The window ``W`` keeps the values since the last detected change. After each new value every
    split ``W = W0 . W1`` is checked; the oldest part is dropped while
    ``|mean(W0) - mean(W1)| > sqrt(2/m * var(W) * ln(2/d)) + 2/(3m) * ln(2/d)``,
    with ``m = 1 / (1/|W0| + 1/|W1|)`` and ``d = delta / |W|``.
    """

    def __init__(self, delta: float = 0.002, min_len: int = 2):
        self.delta, self.min_len = float(delta), int(min_len)
        self.window: list[float] = []

    def _cut(self) -> int | None:
        n = len(self.window)
        if n < 2 * self.min_len:
            return None
        w = np.asarray(self.window, dtype=np.float64)
        var, lg = float(w.var()), float(np.log(2.0 / (self.delta / n)))
        cs = np.cumsum(w)
        for i in range(self.min_len, n - self.min_len + 1):
            n0, n1 = i, n - i
            mu0, mu1 = cs[i - 1] / n0, (cs[-1] - cs[i - 1]) / n1
            m = 1.0 / (1.0 / n0 + 1.0 / n1)
            eps = np.sqrt(2.0 / m * var * lg) + 2.0 / (3.0 * m) * lg
            if abs(mu0 - mu1) > eps:
                return i
        return None

    def update(self, value: float) -> bool:
        """Add ``value``; True if at least one cut (change) was detected."""
        self.window.append(float(value))
        changed = False
        while (c := self._cut()) is not None:
            self.window = self.window[c:]
            changed = True
        return changed


def chunk_means(values: np.ndarray, chunk: int) -> np.ndarray:
    n = len(values) // chunk
    if n == 0:
        return np.asarray([values.mean()]) if len(values) else np.empty(0)
    return values[: n * chunk].reshape(n, chunk).mean(1)


def adwin_cut(ref_values: np.ndarray, new_values: np.ndarray, chunk: int = 250, delta: float = 0.002,
              rng: np.random.Generator | None = None) -> bool:
    """True if ADWIN detects a change while the chunk means of ``new_values`` are added after those
    of ``ref_values``. Both are shuffled first, so the order inside a set carries no signal."""
    rng = rng or np.random.default_rng(0)
    ad = ADWIN(delta)
    for v in chunk_means(rng.permutation(ref_values), chunk):
        ad.update(v)
    hit = False
    for v in chunk_means(rng.permutation(new_values), chunk):
        hit = ad.update(v) or hit
    return hit


def decide(p_value: float, cut: bool, breadth: float, alpha: float = 0.01, beta: float = 0.05) -> str:
    """Decision table of the module docstring (without the ``first`` case)."""
    if p_value >= alpha and not cut:
        return "stable"
    return "regime_change" if breadth >= beta else "anomaly"


# --------------------------------------------------------------------------- gate
class DriftGate:
    """Drift gate for ``run_regime(..., hooks=gate.hooks())`` or direct use via :meth:`assess`.

    ``reference``: callable returning the reference indices (e.g. ``ReplayBuffer.replay_indices``).
    If it is ``None`` or returns an empty array, the gate uses a sample (``ref_size``) of the records
    it let the model train on in the previous experience.
    ``labels``: optional (n,) array over all records (1 fraud, 0 normal, -1 unknown) for the
    simulated analyst and for reporting only.
    """

    def __init__(self, data: TabularData, cfg: GateConfig | dict | None = None,
                 reference: Callable[[], np.ndarray] | None = None, labels: np.ndarray | None = None,
                 seed: int = 0, device="cpu"):
        self.data = data
        self.cfg = cfg if isinstance(cfg, GateConfig) else GateConfig.from_dict(cfg)
        self.reference, self.labels, self.device = reference, labels, device
        self.rng = np.random.default_rng(seed)
        self._prev = np.empty(0, dtype=np.int64)
        self.reports: list[GateReport] = []
        self.last_excluded = np.empty(0, dtype=np.int64)

    def _reference(self) -> np.ndarray:
        ref = np.asarray(self.reference(), dtype=np.int64) if self.reference is not None else np.empty(0, np.int64)
        return ref if len(ref) else self._prev

    def _sample(self, idx: np.ndarray, k: int) -> np.ndarray:
        return idx if len(idx) <= k else self.rng.choice(idx, k, replace=False)

    def assess(self, model: torch.nn.Module, e: int, new_idx: np.ndarray,
               new_scores: np.ndarray | None = None) -> tuple[np.ndarray, GateReport]:
        """Decide on experience ``e`` (0-based). Returns ``(training indices, report)``."""
        t0 = time.perf_counter()
        c = self.cfg
        new_idx = np.asarray(new_idx, dtype=np.int64)
        ref = self._reference()
        if e == 0 or len(ref) < 2:
            rep = GateReport(e + 1, "first", None, float("nan"), float("nan"), False, float("nan"),
                             float("nan"), len(new_idx), 0, 0, round(time.perf_counter() - t0, 2))
            keep, excluded = new_idx, np.empty(0, np.int64)
        else:
            s_new = (score_records(model, self.data, new_idx, device=self.device)
                     if new_scores is None else np.asarray(new_scores, dtype=np.float64))
            s_ref = score_records(model, self.data, ref, device=self.device)
            tau = float(np.quantile(s_ref, c.q))
            above = s_new > tau
            breadth = float(above.mean())
            zr = embed(model, self.data, self._sample(ref, c.n_mmd))
            zn = embed(model, self.data, self._sample(new_idx, c.n_mmd))
            mmd2, p = mmd_permutation_test(zr, zn, c.n_perm, self.rng)
            cut = adwin_cut(s_ref, s_new, c.chunk, c.delta, self.rng)
            decision = decide(p, cut, breadth, c.alpha, c.beta)
            confirmed = None
            if decision == "regime_change":
                confirmed = True
                if self.labels is not None and above.any():
                    confirmed = bool((self.labels[new_idx[above]] == 1).mean() < c.confirm_max_fraud)
            exclude = decision == "anomaly" or (decision == "regime_change" and not confirmed)
            excluded = new_idx[above] if exclude else np.empty(0, np.int64)
            keep = new_idx[~above] if exclude else new_idx
            n_inj = int((self.data.group[excluded] >= 1000).sum())
            rep = GateReport(e + 1, decision, confirmed, float(mmd2), float(p), bool(cut), breadth, tau,
                             len(new_idx), len(excluded), n_inj, round(time.perf_counter() - t0, 2))
        self.last_excluded = excluded
        self._prev = self._sample(keep, c.ref_size)
        self.reports.append(rep)
        return keep, rep

    def before_experience(self, model: torch.nn.Module, e: int, idx: np.ndarray) -> np.ndarray:
        return self.assess(model, e, idx)[0]

    def hooks(self) -> TrainHooks:
        return TrainHooks(before_experience=self.before_experience)

    def report_rows(self) -> list[dict]:
        return [r.as_dict() for r in self.reports]
