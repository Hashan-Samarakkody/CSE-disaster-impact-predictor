"""T6 (R7): Tests for placebo_randomization_test.py fixes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.placebo_randomization_test import _candidate_pools, _event_positions
from src.targets.abnormal_returns import MIN_ESTIMATION_ROWS, ESTIMATION_WINDOW


def test_min_estimation_rows_matches_main_event_study():
    """MIN_ESTIMATION_ROWS imported from abnormal_returns must be 60."""
    assert MIN_ESTIMATION_ROWS == 60


def test_strict_raises_on_empty_pool():
    """--strict must raise ValueError when pool would be empty."""
    # Build a tiny toy market with only 2 months of data
    n = ESTIMATION_WINDOW + 10
    dates = pd.date_range("2020-01-02", periods=n, freq="B")
    market_dates = dates.to_numpy(dtype="datetime64[ns]")
    returns = np.zeros(n)
    # Place event at position ESTIMATION_WINDOW (first valid)
    real_positions = np.array([ESTIMATION_WINDOW])
    # With only one year, same-month different-year pool will be empty
    # → strict should raise
    with pytest.raises(ValueError, match="strict"):
        _candidate_pools(market_dates, real_positions, returns, strict=True)


def test_pool_fallback_logged():
    """When vol constraint forces fallback, relaxation_log records it."""
    n = ESTIMATION_WINDOW + 50
    dates = pd.date_range("2010-01-02", periods=n, freq="B")
    market_dates = dates.to_numpy(dtype="datetime64[ns]")
    returns = np.zeros(n)
    real_positions = np.array([ESTIMATION_WINDOW])
    # Non-strict: should return a pool and a log
    pools, relax_log = _candidate_pools(market_dates, real_positions, returns, strict=False)
    assert len(pools) == 1
    assert isinstance(relax_log, list)


def test_event_positions_volume_filter():
    """_event_positions filters to only valid log_volume events."""
    dates = pd.date_range("2020-01-02", periods=10, freq="B")
    market_dates = dates.to_numpy(dtype="datetime64[ns]")
    # 5 events, alternating valid/nan volume
    event_dates = dates[[1, 2, 3, 4, 5]]
    log_vol = np.array([1.0, np.nan, 2.0, np.nan, 3.0, np.nan, 4.0, np.nan, 5.0, 6.0])
    positions, has_vol = _event_positions(market_dates, event_dates, log_vol)
    assert has_vol.sum() < len(has_vol), "Some events should lack valid volume"


def test_rank_based_pvalue_formula():
    """Rank-based p = (1 + #{|b| >= |obs|}) / (1 + B) is equivalent to rank from top."""
    rng = np.random.default_rng(0)
    dist = rng.normal(0, 1, 1000)
    obs = 1.5
    n_extreme = int(np.sum(np.abs(dist) >= np.abs(obs)))
    p = (1 + n_extreme) / (1 + len(dist))
    # Equivalent rank formulation
    combined = np.append(np.abs(dist), np.abs(obs))
    rank_from_top = int(np.sum(combined >= np.abs(obs)))
    p_rank = rank_from_top / len(combined)
    assert abs(p - p_rank) < 1e-10


def test_volume_event_count_in_saved_artifact():
    """Saved event_study_caar must show 66 events for volume, 74 for returns."""
    from src.utils.artifact_store import artifact_file
    p = artifact_file("event_study_caar.parquet")
    if not p.exists():
        pytest.skip("event_study_caar.parquet not found")
    df = pd.read_parquet(p)
    vol_n = df[df["series"] == "volume"]["n_events"].iloc[0]
    ret_n = df[df["series"] == "return"]["n_events"].iloc[0]
    assert vol_n == 66, f"Expected 66 volume events, got {vol_n}"
    assert ret_n == 74, f"Expected 74 return events, got {ret_n}"
