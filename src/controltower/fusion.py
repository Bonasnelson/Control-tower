"""Score fusion and count scores of test 2 (docs/design/test2_prereg.md, changelog #63). All label-free.

Within one experience every detector's scores become rank p-values (conformal-style, upper tail):
``p_i = #{j : s_j >= s_i} / (n + 1)``. Two combination rules:

* Fisher:  ``T = -2 sum_k log p_k``  (rewards agreement; research report 16);
* min-p (Tippett / Bonferroni):  ``T = -log min_k p_k``  (keeps the single most extreme detector; report 18).

Count scores (report 18), fitted on the past experiences E1..E_{e-1} before scoring E_e:

* ``tail``: exact upper-tail p-value of the first numerical field (the amount), ``-log((#{fit >= x} + 1)/(n + 1))``;
* ``oe_max``: largest observed-vs-expected pair ratio over all field pairs,
  ``max_{a<b} log((c_a c_b / n + 1) / (c_ab + 1))`` with c = counts in the fit set (numerics binned).

Caveat for the report: ``tail`` and ``oe_max`` match how the anomalies are injected (amounts far above the
99.9% quantile; field values copied across departments), so their gains are secondary analyses only.

Test 3 (docs/design/test3_prereg.md, changelog #66), from research reports 21 and 22:

* ``LearnedWeights``: weighted Fisher ``T = sum_k w_k (-log p_k)``. The weights come from logistic regression on the
  analyst's verdicts for the alerts of past experiences (the top budget of the score in use); clipped at 0 and
  scaled to sum to K; equal weights until both verdicts have been seen at least ``min_class`` times;
* ``spot_threshold``: peaks-over-threshold alert threshold at false-alarm risk ``q`` (Siffer et al. 2017): a
  generalised Pareto fit to the exceedances over the ``u_q`` quantile of the batch,
  ``z_q = u + (sigma / xi) ((q n / N_u)^(-xi) - 1)``.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import genpareto, rankdata
from sklearn.linear_model import LogisticRegression


def rank_pvalues(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    return rankdata(-s, method="max") / (len(s) + 1)


def fisher(*scores: np.ndarray) -> np.ndarray:
    return -2.0 * np.sum([np.log(rank_pvalues(s)) for s in scores], axis=0)


def minp(*scores: np.ndarray) -> np.ndarray:
    return -np.log(np.min([rank_pvalues(s) for s in scores], axis=0))


class CountScorer:
    """Counts of the discrete fields (``stream_baselines.discrete_fields``) and the raw amount on ``fit``."""

    def __init__(self, codes: np.ndarray, cards: list[int], amount: np.ndarray, fit: np.ndarray):
        x = codes[np.asarray(fit)]
        self.codes, self.cards, self.amount, self.n = codes, list(cards), amount, len(x)
        self.marg = [np.bincount(x[:, j], minlength=cards[j]).astype(np.float64) for j in range(x.shape[1])]
        self.pairs = {}
        for a in range(x.shape[1]):
            for b in range(a + 1, x.shape[1]):
                k, c = np.unique(x[:, a] * cards[b] + x[:, b], return_counts=True)
                self.pairs[a, b] = (k, c.astype(np.float64))
        self.sorted_amount = np.sort(amount[np.asarray(fit)])

    def tail(self, idx: np.ndarray) -> np.ndarray:
        ge = len(self.sorted_amount) - np.searchsorted(self.sorted_amount, self.amount[idx], side="left")
        return -np.log((ge + 1) / (self.n + 1))

    def oe_max(self, idx: np.ndarray) -> np.ndarray:
        y = self.codes[idx]
        cy = np.column_stack([self.marg[j][y[:, j]] for j in range(y.shape[1])])
        best = np.full(len(idx), -np.inf)
        for (a, b), (k, c) in self.pairs.items():
            q = y[:, a] * self.cards[b] + y[:, b]
            pos = np.clip(np.searchsorted(k, q), 0, len(k) - 1)
            cab = np.where(k[pos] == q, c[pos], 0.0)
            best = np.maximum(best, np.log((cy[:, a] * cy[:, b] / self.n + 1) / (cab + 1)))
        return best


def neglogp(*scores: np.ndarray) -> np.ndarray:
    """n x K matrix of -log rank p-values, one column per detector."""
    return np.column_stack([-np.log(rank_pvalues(s)) for s in scores])


class LearnedWeights:
    """Detector weights learned from the analyst's verdicts on past alerts (label use: the M4 analyst only)."""

    def __init__(self, k: int, budget: float = 0.01, min_class: int = 3, c: float = 1.0):
        self.k, self.budget, self.min_class, self.c = k, budget, min_class, c
        self.X: list[np.ndarray] = []
        self.y: list[int] = []
        self.w = np.ones(k)

    def score(self, *scores: np.ndarray) -> np.ndarray:
        return neglogp(*scores) @ self.w

    def review(self, verdicts: np.ndarray, *scores: np.ndarray) -> np.ndarray:
        """Record the verdicts (1 = fraud) for the top-budget alerts of the current score, then refit.
        ``verdicts`` covers the whole experience; only the alerted records are read. Returns the alert indices."""
        X = neglogp(*scores)
        top = np.argsort(-(X @ self.w), kind="stable")[:max(1, int(np.ceil(self.budget * len(X))))]
        self.X.append(X[top])
        self.y.extend(np.asarray(verdicts)[top].astype(int).tolist())
        y = np.asarray(self.y)
        if min(y.sum(), len(y) - y.sum()) >= self.min_class:
            w = np.clip(LogisticRegression(C=self.c, max_iter=1000).fit(np.vstack(self.X), y).coef_[0], 0, None)
            self.w = w / w.sum() * self.k if w.sum() > 0 else np.ones(self.k)
        return top


def spot_threshold(s: np.ndarray, q: float = 5e-3, u_q: float = 0.95) -> float:
    s = np.asarray(s, dtype=np.float64)
    u = np.quantile(s, u_q)
    exc = s[s > u] - u
    xi, _, sigma = genpareto.fit(exc, floc=0)
    r = q * len(s) / len(exc)
    return float(u - sigma * np.log(r) if abs(xi) < 1e-6 else u + sigma / xi * (r ** (-xi) - 1))
