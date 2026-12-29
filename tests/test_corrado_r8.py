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


def test_pre_event_sessions_are_also_estimation_sessions():
    """The overlap the de-duplication exists for: k <= 0 dates are residual dates."""
    panel, _ = _panel()
    pre = panel.event_time <= 0
    assert pre.sum() == 6, "EVENT_WINDOW should open six sessions before the origin"

    for i in range(panel.abnormal.shape[0]):
        est_dates = panel.estimation_residuals[i].index
        assert pd.Index(panel.event_window_dates[i][pre]).isin(est_dates).all()


def test_no_session_is_ranked_twice():
    """Every ranked session is distinct, and each event-window date resolves to one."""
    panel, _ = _panel()
    for i in range(panel.abnormal.shape[0]):
        est = panel.estimation_residuals[i]
        window = pd.Series(panel.abnormal[i], index=panel.event_window_dates[i])
        pool = pd.concat([est, window[~window.index.isin(est.index)]])

        assert not pool.index.duplicated().any(), "a session entered the pool twice"
        # 250 estimation sessions + the 20 forward sessions, not 250 + 26.
        assert len(pool) == len(est) + int((panel.event_time >= 1).sum())


def test_statistic_matches_an_independent_single_rank_implementation():
    panel, _ = _panel()
    n_events, n_sessions = panel.abnormal.shape
    centred = np.full((n_events, n_sessions), np.nan)
    for i in range(n_events):
        est = panel.estimation_residuals[i]
        dates = panel.event_window_dates[i]
        window = pd.Series(panel.abnormal[i], index=dates)
        pool = pd.concat([est, window[~window.index.isin(est.index)]])
        ranks = pool.rank()
        centred[i] = ranks.reindex(dates).to_numpy(float) - (int(pool.notna().sum()) + 1) / 2.0

    window_mask = panel.event_time <= 5
    daily_mean = np.nanmean(centred, axis=0)
    sigma = float(np.sqrt(np.mean(daily_mean[np.isfinite(daily_mean)] ** 2)))
    selected = np.nanmean(centred[:, window_mask], axis=0)
    selected = selected[np.isfinite(selected)]
    expected_t = float(np.sum(selected) / (np.sqrt(len(selected)) * sigma))

    t_stat, _ = corrado_rank_t(panel, upto_k=5)
    assert t_stat == pytest.approx(expected_t, rel=1e-12)


def test_a_gap_in_the_estimation_window_does_not_shift_the_alignment():
    """A non-finite session is dropped from the residuals; date matching survives it."""
    rng = np.random.default_rng(1)
    n = 400
    dates = pd.bdate_range("2010-01-01", periods=n)
    values = rng.normal(0, 0.01, n)
    values[295] = np.nan  # inside the estimation window, before the k<=0 sessions
    frame = pd.DataFrame({"date": dates, "log_return": values,
                          "sp500_log_return": rng.normal(0, 0.01, n)})
    panel = build_abnormal_panel(frame, [dates[320]], model="mean")

    est_dates = panel.estimation_residuals[0].index
    assert pd.Timestamp(dates[295]) not in est_dates, "the gap must really be dropped"
    t_stat, p = corrado_rank_t(panel, upto_k=5)
    assert np.isfinite(t_stat) and np.isfinite(p)


def test_event_window_opens_before_the_origin():
    """Guards the constant the de-duplication depends on."""
    assert EVENT_WINDOW[0] < 1, "no overlap to de-duplicate if the window starts at k>=1"
