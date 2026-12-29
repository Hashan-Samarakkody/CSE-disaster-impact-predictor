"""R8 (RC-09): the Corrado rank test must rank each session exactly once.

EVENT_WINDOW starts at k = -5, and event times k <= 0 are the same calendar
sessions as the final estimation residuals. Concatenating the residuals with the
whole event window ranked those six sessions per event twice, which inflates the
rank denominator and shifts every centred rank.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.evaluation.event_study import (EVENT_WINDOW, build_abnormal_panel,
                                        corrado_rank_t)


def _panel(n_sessions: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n_sessions)
    frame = pd.DataFrame({
        "date": dates,
        "log_return": rng.normal(0, 0.01, n_sessions),
        "sp500_log_return": rng.normal(0, 0.01, n_sessions),
    })
    event_dates = [dates[300], dates[330]]
    return build_abnormal_panel(frame, event_dates), frame


def test_pre_event_values_match_the_estimation_residuals():
    """The premise of the de-duplication: k <= 0 IS the tail of the residuals."""
    panel, _ = _panel()
    pre = panel.event_time <= 0
    assert pre.sum() == 6, "EVENT_WINDOW should open six sessions before the origin"

    for i in range(panel.abnormal.shape[0]):
        est = panel.estimation_residuals[i].to_numpy()
        np.testing.assert_allclose(est[len(est) - int(pre.sum()):],
                                   panel.abnormal[i][pre], atol=1e-12)


def test_no_session_is_ranked_twice():
    """Reproduce the statistic by ranking each session once; it must agree."""
    panel, _ = _panel()
    pre = panel.event_time <= 0
    n_overlap = int(pre.sum())
    n_events, n_sessions = panel.abnormal.shape

    centred = np.full((n_events, n_sessions), np.nan)
    for i in range(n_events):
        est = panel.estimation_residuals[i].to_numpy()
        # Each distinct session appears exactly once in `observations`.
        observations = np.concatenate([est, panel.abnormal[i][~pre]])
        assert len(observations) == len(est) + n_sessions - n_overlap
        ranks = pd.Series(observations).rank().to_numpy()
        expected = (len(observations) + 1) / 2.0
        split = len(est) - n_overlap
        centred[i, pre] = ranks[split:len(est)] - expected
        centred[i, ~pre] = ranks[len(est):] - expected

    window = (panel.event_time >= panel.event_time[0]) & (panel.event_time <= 5)
    daily_mean = np.nanmean(centred, axis=0)
    sigma = float(np.sqrt(np.mean(daily_mean[np.isfinite(daily_mean)] ** 2)))
    selected = np.nanmean(centred[:, window], axis=0)
    expected_t = float(np.sum(selected) / (np.sqrt(len(selected)) * sigma))

    t_stat, _ = corrado_rank_t(panel, upto_k=5)
    assert t_stat == pytest.approx(expected_t, rel=1e-12)


def test_misaligned_window_raises_rather_than_double_ranking():
    """If k <= 0 stops matching the residuals, the de-duplication is unsound."""
    panel, _ = _panel()
    pre = panel.event_time <= 0
    corrupted = panel._replace(abnormal=panel.abnormal.copy())
    corrupted.abnormal[0, np.flatnonzero(pre)[0]] += 1.0

    with pytest.raises(ValueError, match="k<=0"):
        corrado_rank_t(corrupted, upto_k=5)


def test_event_window_opens_before_the_origin():
    """Guards the constant the de-duplication depends on."""
    assert EVENT_WINDOW[0] < 1, "no overlap to de-duplicate if the window starts at k>=1"
