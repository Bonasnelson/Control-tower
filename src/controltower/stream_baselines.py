"""Baselines in the predict-then-learn protocol of ``scripts/run_pipeline.py`` (changelog #48).

Fresh-model regimes (a new masked-feature model, trained from scratch, no replay / EWC / gate):

* ``sel``       - after each experience, retrain on that experience only;
* ``jel``       - after each experience, retrain on all experiences so far;
* ``quarterly`` - retrain on all experiences so far after E1, E4, E7 (every 3 experiences), frozen in between;
* ``window``    - after each experience, retrain on the last 3 experiences.

Model-free regimes (refit before scoring each experience E_e, e >= 2, on E_1..E_{e-1}):

* ``iforest`` - Isolation Forest (200 trees) on the frequency features of ``scoring.frequency_features``
  (relative frequency of each categorical value + the numerical fields), fit set subsampled to 50,000;
* ``xgboost`` - XGBoost on the labelled records (label 0/1) of E_1..E_{e-1} (delayed labels), features =
  integer category codes + numerical fields; all scores are 0 while no fraud label has been seen.

``alert_volume`` is the hypothesis metric: the share of scored records that must be alerted, highest score
first, to catch ``recall`` of the known fraud.
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from controltower.data.payments import TabularData
from controltower.scoring import frequency_features

FRESH = ("sel", "jel", "quarterly", "window", "frozen")
MODEL_FREE = ("iforest", "xgboost", "chowliu")
REGIMES = ("continual",) + FRESH + MODEL_FREE
MAX_FIT = 50_000


def retrain_window(regime: str, e: int) -> list[int] | None:
    """Experiences (0-based) a fresh model is trained on after experience ``e``; None = keep the model."""
    if regime == "sel":
        return [e]
    if regime == "jel":
        return list(range(e + 1))
    if regime == "window":
        return list(range(max(0, e - 2), e + 1))
    if regime == "quarterly":
        return list(range(e + 1)) if e % 3 == 0 else None
    if regime == "frozen":  # clean test: trained on E1 only, never updated
        return [0] if e == 0 else None
    raise ValueError(f"not a fresh-model regime: {regime!r}")


def alert_volume(scores: np.ndarray, labels: np.ndarray, recall: float = 0.8) -> float:
    """Share of records alerted (highest score first) to catch ``recall`` of the fraud (label 1).
    NaN when there is no fraud. Ties are broken by position (stable sort)."""
    pos = np.asarray(labels) == 1
    if not pos.any():
        return float("nan")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    need = int(np.ceil(recall * pos.sum()))
    k = int(np.searchsorted(np.cumsum(pos[order]), need) + 1)
    return k / len(scores)


def _subsample(idx: np.ndarray, rng: np.random.Generator, k: int = MAX_FIT) -> np.ndarray:
    return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))


def iforest_scores(data: TabularData, fit_idx: np.ndarray, eval_idx: np.ndarray, seed: int = 0,
                   threads: int = 1) -> np.ndarray:
    fit_idx = _subsample(np.asarray(fit_idx), np.random.default_rng(seed))
    forest = IsolationForest(n_estimators=200, contamination="auto", random_state=seed, n_jobs=threads)
    forest.fit(frequency_features(data, fit_idx, fit_idx))
    return -forest.score_samples(frequency_features(data, fit_idx, np.asarray(eval_idx)))


def discrete_fields(data: TabularData, ref_idx: np.ndarray, n_bins: int = 20) -> tuple[np.ndarray, list[int]]:
    """All fields as integer codes: the categorical codes, then each numerical field cut into ``n_bins``
    equal-frequency bins fitted on ``ref_idx`` (E1). Returns (codes for every record, cardinalities)."""
    cols, cards = [data.cat[:, j].astype(np.int64) for j in range(data.cat.shape[1])], list(data.cardinalities)
    for j in range(data.num.shape[1]):
        edges = np.unique(np.quantile(data.num[ref_idx, j], np.linspace(0, 1, n_bins + 1)[1:-1]))
        cols.append(np.searchsorted(edges, data.num[:, j], side="right").astype(np.int64))
        cards.append(len(edges) + 1)
    return np.column_stack(cols), cards


def chowliu_scores(codes: np.ndarray, cards: list[int], fit_idx: np.ndarray, eval_idx: np.ndarray,
                   alpha: float = 1.0) -> np.ndarray:
    """Chow-Liu tree baseline (docs/design/clean_test_prereg.md §5): ``-log p(x)`` under the maximum-mutual-
    information spanning tree fitted on ``fit_idx``, rooted at field 0, add-``alpha`` smoothing."""
    x, f = codes[np.asarray(fit_idx)], len(cards)
    n = len(x)
    marg = [np.bincount(x[:, j], minlength=cards[j]).astype(np.float64) for j in range(f)]

    def joint(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:  # sparse: sorted pair keys a*K_b+b, counts
        keys, counts = np.unique(x[:, a] * cards[b] + x[:, b], return_counts=True)
        return keys, counts.astype(np.float64)

    def lookup(keys: np.ndarray, counts: np.ndarray, q: np.ndarray) -> np.ndarray:
        pos = np.clip(np.searchsorted(keys, q), 0, len(keys) - 1)
        return np.where(keys[pos] == q, counts[pos], 0.0)

    mi = np.zeros((f, f))
    for a in range(f):
        for b in range(a + 1, f):
            keys, j = joint(a, b)
            pa, pb = marg[a][keys // cards[b]], marg[b][keys % cards[b]]
            mi[a, b] = mi[b, a] = float((j / n * np.log(j * n / (pa * pb))).sum())
    # maximum spanning tree (Prim from field 0): parent[child]
    parent, in_tree = {}, {0}
    while len(in_tree) < f:
        best = max(((mi[a, b], a, b) for a in in_tree for b in range(f) if b not in in_tree))
        parent[best[2]] = best[1]
        in_tree.add(best[2])
    y = codes[np.asarray(eval_idx)]
    out = -np.log((marg[0][y[:, 0]] + alpha) / (n + alpha * cards[0]))
    for child, par in parent.items():
        keys, j = joint(par, child)
        num = lookup(keys, j, y[:, par] * cards[child] + y[:, child]) + alpha
        den = marg[par][y[:, par]] + alpha * cards[child]
        out -= np.log(num / den)
    return out


def raw_features(data: TabularData, idx: np.ndarray) -> np.ndarray:
    return np.column_stack([data.cat[idx].astype(np.float32), data.num[idx].astype(np.float32)])


def xgboost_scores(data: TabularData, labels: np.ndarray, fit_idx: np.ndarray, eval_idx: np.ndarray,
                   seed: int = 0, threads: int = 1) -> tuple[np.ndarray, int]:
    """Returns (scores, number of labelled training records)."""
    from xgboost import XGBClassifier
    fit_idx = np.asarray(fit_idx)
    lab = fit_idx[np.isin(labels[fit_idx], (0, 1))]
    y = labels[lab]
    if len(lab) == 0 or y.sum() == 0 or y.sum() == len(y):
        return np.zeros(len(eval_idx)), int(len(lab))
    clf = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, tree_method="hist",
                        scale_pos_weight=float((y == 0).sum() / max(y.sum(), 1)), random_state=seed,
                        n_jobs=threads, eval_metric="aucpr")
    clf.fit(raw_features(data, lab), y)
    return clf.predict_proba(raw_features(data, np.asarray(eval_idx)))[:, 1], int(len(lab))
