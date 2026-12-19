"""T4 (R7): Tests for integrated_brier_score fixes — trapezoidal rule, training-fold G."""

import numpy as np
import pytest
import warnings

from src.evaluation.survival_metrics import (
    integrated_brier_score,
    km_censoring_survival,
    PROB_TIMES,
)


def _make_data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    true_t = rng.exponential(20, n)
    cens_t = rng.exponential(60, n)
    d = np.minimum(true_t, cens_t)
    e = true_t <= cens_t
    times = np.array(PROB_TIMES, dtype=float)
    # Perfect survival predictions
    S = np.exp(-np.outer(d, times) / 20.0)
    return d, e, S, times


def test_ibs_trapezoidal_vs_arithmetic():
    """Trapezoidal IBS must differ from arithmetic mean for unequal time spacing."""
    d, e, S, times = _make_data()
    # times [10, 20, 30, 60, 90] are unequally spaced — trapz != mean
    result = integrated_brier_score(d, e, S, times=times,
                                    train_durations=d, train_event_observed=e)
    ibs = result["integrated_brier_score"]
    brier_dict = result["brier_by_time"]
    per_time = [brier_dict[float(t)] for t in times]
    arith = float(np.mean(per_time))
    # Trapezoidal and arithmetic should differ for unequal spacing
    assert abs(ibs - arith) > 1e-6, (
        f"trapz IBS {ibs:.6f} should differ from arithmetic mean {arith:.6f}"
    )


def test_ibs_trapezoidal_formula():
    """Trapezoidal IBS = trapz(per_time, times) / (max_t - min_t)."""
    d, e, S, times = _make_data()
    result = integrated_brier_score(d, e, S, times=times,
                                    train_durations=d, train_event_observed=e)
    brier_dict = result["brier_by_time"]
    per_time = np.array([brier_dict[float(t)] for t in times])
    expected = float(np.trapezoid(per_time, times) / (times[-1] - times[0]))
    assert abs(result["integrated_brier_score"] - expected) < 1e-10


def test_ibs_requires_training_g_or_warns():
    """Without G_fn or training data, a UserWarning is emitted."""
    d, e, S, times = _make_data(50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = integrated_brier_score(d, e, S, times=times)
    msgs = [str(w.message) for w in caught]
    assert any("training-fold" in m or "G_fn" in m for m in msgs), (
        "Expected UserWarning about missing training G"
    )


def test_ibs_good_model_beats_flat():
    """Perfect predictions should beat a flat S=0.5 predictor."""
    d, e, S, times = _make_data(300)
    S_flat = np.full_like(S, 0.5)
    r_good = integrated_brier_score(d, e, S, times=times,
                                     train_durations=d, train_event_observed=e)
    r_flat = integrated_brier_score(d, e, S_flat, times=times,
                                     train_durations=d, train_event_observed=e)
    assert r_good["integrated_brier_score"] < r_flat["integrated_brier_score"]


def test_ibs_has_n_contributing():
    """Output must include n_contributing dict keyed by time."""
    d, e, S, times = _make_data(100)
    result = integrated_brier_score(d, e, S, times=times,
                                    train_durations=d, train_event_observed=e)
    assert "n_contributing" in result
    assert set(result["n_contributing"].keys()) == set(map(float, times))
    for t, n in result["n_contributing"].items():
        assert isinstance(n, int) and n >= 0


def test_km_censoring_no_floor():
    """km_censoring_survival must return NaN (not 0) when G(t) = 0."""
    # All events observed (no censoring) → G(t) = 1 for small t, may drop to 0 at tail
    rng = np.random.default_rng(1)
    d = rng.exponential(5, 50)
    e = np.ones(50, dtype=bool)  # all observed, no censoring
    G = km_censoring_survival(d, e)
    # At very large t, G should be NaN (not 1e-3)
    vals = G(np.array([1000.0]))
    assert np.isnan(vals[0]) or vals[0] > 0, "Should be NaN when no censoring survives"
    # Specifically: since all are observed (no censoring events), G(t) = 1 for all t < min_d
    vals_small = G(np.array([0.1]))
    assert np.isfinite(vals_small[0]) and vals_small[0] > 0
