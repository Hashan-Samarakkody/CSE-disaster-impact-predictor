"""R8 (RC-07): IPCW weights must use G(t) at risk and G(T-) for events.

The tagged implementation used the left limit for both. On the integer session
grid the two differ whenever a censoring time equals t, so every at-risk weight
was taken from the pre-jump value of the censoring curve.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.survival_metrics import (integrated_brier_score,
                                             km_censoring_survival)

# One censoring event at t = 10; recoveries at 5, 15, 20.
TRAIN_D = np.array([5.0, 10.0, 15.0, 20.0])
TRAIN_E = np.array([True, False, True, True])


def test_left_limit_differs_from_G_at_a_censoring_time():
    """G(10-) is the pre-jump value and must exceed G(10)."""
    G = km_censoring_survival(TRAIN_D, TRAIN_E)
    g_left = float(G(np.array([10.0]), left=True)[0])
    g_at = float(G(np.array([10.0]), left=False)[0])

    assert g_left > g_at, "the censoring jump at t=10 must separate G(10-) from G(10)"
    assert g_left == pytest.approx(1.0), "no censoring strictly before t=10"
    assert g_at == pytest.approx(2.0 / 3.0), "3 at risk at t=10, 1 censoring event"


def test_left_limit_equals_G_away_from_a_censoring_time():
    """With no jump at t the two agree, so the fix only moves the tied case."""
    G = km_censoring_survival(TRAIN_D, TRAIN_E)
    for t in (3.0, 7.0, 12.0):
        assert float(G(np.array([t]), left=True)[0]) == pytest.approx(
            float(G(np.array([t]), left=False)[0]))


def test_at_risk_weight_uses_G_not_the_left_limit():
    """The at-risk Brier term must be scaled by 1/G(t), not 1/G(t-)."""
    d = np.array([20.0, 20.0])
    e = np.array([True, True])
    times = np.array([10.0, 20.0])
    S = np.full((2, 2), 1.0)  # predicts survival; both rows are at risk at t=10

    out = integrated_brier_score(d, e, S, times=times,
                                 train_durations=TRAIN_D, train_event_observed=TRAIN_E)

    G = km_censoring_survival(TRAIN_D, TRAIN_E)
    g_at_10 = float(G(np.array([10.0]), left=False)[0])
    # Both rows at risk at t=10, target 1, prediction S=1 -> squared error 0.
    assert out["brier_by_time"][10.0] == pytest.approx(0.0)

    S_wrong = np.zeros((2, 2))  # predicts recovery; squared error 1 per row
    out_wrong = integrated_brier_score(d, e, S_wrong, times=times,
                                       train_durations=TRAIN_D,
                                       train_event_observed=TRAIN_E)
    assert out_wrong["brier_by_time"][10.0] == pytest.approx(1.0 / g_at_10)


def test_G_is_estimated_from_training_data_only():
    """Held-out durations must not enter the censoring curve."""
    # Held-out censoring at 4 and 6; the training fold censors only at 10, so the
    # weight for the recovery at T = 8 differs between the two curves.
    d = np.array([2.0, 4.0, 6.0, 8.0])
    e = np.array([True, False, False, True])
    times = np.array([8.0, 20.0])
    S = np.ones((4, 2))  # predicts survival for rows that have recovered

    from_train = integrated_brier_score(d, e, S, times=times,
                                        train_durations=TRAIN_D,
                                        train_event_observed=TRAIN_E)
    with pytest.warns(UserWarning):
        from_heldout = integrated_brier_score(d, e, S, times=times,
                                              allow_missing_weights=True)

    assert float(km_censoring_survival(TRAIN_D, TRAIN_E)(np.array([8.0]))[0]) == \
        pytest.approx(1.0), "training fold has no censoring before t=8"
    assert (from_train["brier_by_time"][8.0]
            != pytest.approx(from_heldout["brier_by_time"][8.0]))


def test_zero_weight_raises_and_is_counted():
    """Positivity: a weight the censoring curve cannot supply is not silently dropped."""
    # Last training observation is censored, so G falls to 0 at t = 10.
    train_d, train_e = np.array([5.0, 10.0]), np.array([True, False])
    d = np.array([20.0])
    e = np.array([True])
    times = np.array([10.0, 20.0])
    S = np.zeros((1, 2))

    with pytest.raises(ValueError, match="G = 0"):
        integrated_brier_score(d, e, S, times=times,
                               train_durations=train_d, train_event_observed=train_e)

    out = integrated_brier_score(d, e, S, times=times,
                                 train_durations=train_d, train_event_observed=train_e,
                                 allow_missing_weights=True)
    assert out["n_dropped"][10.0] == 1
    assert out["n_contributing"][10.0] == 0


def test_n_dropped_is_zero_when_every_weight_is_available():
    d = np.array([12.0, 18.0])
    e = np.array([True, True])
    times = np.array([10.0, 15.0])
    S = np.full((2, 2), 0.5)

    out = integrated_brier_score(d, e, S, times=times,
                                 train_durations=TRAIN_D, train_event_observed=TRAIN_E)
    assert set(out["n_dropped"].values()) == {0}
