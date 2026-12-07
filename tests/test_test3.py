"""Test 3 (docs/design/test3_prereg.md, changelog #66): learned detector weights and the SPOT alert threshold."""
import numpy as np

from controltower.fusion import LearnedWeights, fisher, neglogp, spot_threshold


def test_learned_weights_start_equal_and_learn_the_useful_detector():
    rng = np.random.default_rng(0)
    lw = LearnedWeights(2, budget=0.05)
    n = 1000
    y = np.zeros(n, int)
    y[:30] = 1
    good = rng.normal(size=n) + 4 * y           # detector that separates fraud
    noise = rng.normal(size=n)                  # detector that does not
    assert np.allclose(lw.score(good, noise), fisher(good, noise) / 2)   # equal weights: Fisher up to scale
    assert np.allclose(neglogp(good, noise).sum(1), fisher(good, noise) / 2)
    for _ in range(3):
        noise2 = rng.normal(size=n)
        top = lw.review(y, good, noise2)
        assert len(top) == 50
    assert lw.w[0] > lw.w[1] and np.isclose(lw.w.sum(), 2)


def test_learned_weights_wait_for_both_verdicts():
    lw = LearnedWeights(2, budget=0.01, min_class=3)
    s = np.arange(500, dtype=float)
    lw.review(np.zeros(500), s, s)              # only "normal" verdicts: weights stay equal
    assert np.array_equal(lw.w, np.ones(2))


def test_spot_threshold_controls_the_false_alarm_count():
    rng = np.random.default_rng(1)
    s = rng.exponential(size=200_000)
    for q in (5e-3, 1e-3):
        thr = spot_threshold(s, q=q)
        assert np.isclose(np.exp(-thr), q, rtol=0.15)       # exponential tail: P(S > z) = exp(-z)
        assert abs((s > thr).mean() - q) < 0.2 * q


def test_make_test_tables_reads_only_stats_files(tmp_path):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mtt", Path(__file__).resolve().parents[1] / "scripts" / "make_test_tables.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    d = {"tests": [{"city": "chicago", "hypothesis": "H8", "comparison": "F3 vs FPF", "mean_diff": 0.1, "ci_low": 0.05,
                    "ci_high": 0.15, "seeds_in_favour": 8, "n": 8, "p_holm": 0.0156, "supported": True}],
         "runs": [{"city": c, "seed": s, "arm": a, "auprc": 0.5, "alert_volume": 1.0, "ap_global": 0.4, "ap_local": 0.6,
                   "train_min": 10.0} for c in ("philadelphia", "chicago") for s in (1, 2) for a in ("P", "F3")]}
    tex = m.tests_table([("Test 3", "28--35", d)])
    assert "Fisher(P, F, IF) $>$ Fisher(P, F)" in tex and "& yes \\\\" in tex and "$0.016$" in tex
    arms = m.arms_table("Test 3", "28--35", d, ["P", "F3", "absent"])
    assert arms.count("\\\n") >= 4 and "absent" not in arms
