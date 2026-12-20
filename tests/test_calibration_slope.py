"""T3 (R7): Tests for logistic recalibration fix in _calibration_slope."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_direction_predictions import _calibration_slope


def test_calibration_slope_logistic_recovers_true_slope():
    """With true logistic slope 0.6 and known intercept, recover within 0.12."""
    rng = np.random.default_rng(42)
    n = 500
    # Generate from logistic model with slope 0.6, intercept 0.3
    logits_in = rng.normal(0, 1, n)
    prob_true = 1 / (1 + np.exp(-(0.3 + 0.6 * logits_in)))
    y = rng.binomial(1, prob_true).astype(float)
    # 'y_prob' as sigmoid of logits_in
    y_prob = 1 / (1 + np.exp(-logits_in))

    slope, intercept = _calibration_slope(y, y_prob)
    assert not np.isnan(slope), "slope should not be NaN"
    assert abs(slope - 0.6) < 0.12, f"slope {slope:.4f} not within 0.12 of 0.6"
    assert abs(intercept - 0.3) < 0.3, f"intercept {intercept:.4f} not close to 0.3"


def test_calibration_slope_well_calibrated_near_one():
    """Well-calibrated model should return slope close to 1."""
    rng = np.random.default_rng(7)
    n = 500
    logits = rng.normal(0, 1, n)
    prob = 1 / (1 + np.exp(-logits))
    y = rng.binomial(1, prob).astype(float)

    slope, intercept = _calibration_slope(y, prob)
    assert not np.isnan(slope)
    assert 0.5 < slope < 2.0, f"Well-calibrated slope {slope:.4f} should be near 1"


def test_calibration_slope_too_few_obs():
    """Fewer than 5 valid observations returns (nan, nan)."""
    slope, intercept = _calibration_slope(
        np.array([0, 1, 0]), np.array([0.5, 0.5, 0.5])
    )
    assert np.isnan(slope)
    assert np.isnan(intercept)


def test_calibration_slope_one_class_raises():
    """Single class raises ValueError (no discrimination possible)."""
    y = np.ones(20, dtype=float)
    p = np.full(20, 0.7)
    with pytest.raises(ValueError, match="one class"):
        _calibration_slope(y, p)


def test_calibration_slope_h10_logistic_values():
    """h=10 logistic: slope≈0.464, intercept≈0.562 (from mentoring audit)."""
    from src.utils.artifact_store import artifact_file
    p = artifact_file("aspi_direction_diagnostics.parquet")
    if not p.exists():
        pytest.skip("aspi_direction_diagnostics.parquet not generated")
    diag = pd.read_parquet(p)
    row = diag[(diag["horizon"] == 10) & (diag["model"] == "logistic")]
    if len(row) == 0:
        pytest.skip("h=10 logistic not in diagnostics")
    slope = float(row["calibration_slope"].iloc[0])
    intercept = float(row["calibration_intercept"].iloc[0])
    # Only check if the file has been regenerated (OLS gives 0.0860, logistic gives ~0.464)
    if abs(slope - 0.086) < 0.01:
        pytest.skip("calibration_slope predates R7-T3 fix (OLS value 0.086 detected)")
    assert abs(slope - 0.464) < 0.05, f"Expected slope≈0.464 got {slope:.4f}"
    assert abs(intercept - 0.562) < 0.05, f"Expected intercept≈0.562 got {intercept:.4f}"
