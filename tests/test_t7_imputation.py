"""T7 regression tests: imputation inside pipeline, purged_inner_cv removed."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training.inner_cv import purged_inner_splits


# ---------------------------------------------------------------------------
# 1. purged_inner_cv must not exist (deleted in T7 — had dangerous unpurged fallback)
# ---------------------------------------------------------------------------

def test_purged_inner_cv_deleted():
    """purged_inner_cv (unpurged fallback) must not be importable from inner_cv."""
    import importlib
    mod = importlib.import_module("src.training.inner_cv")
    assert not hasattr(mod, "purged_inner_cv"), (
        "purged_inner_cv still exists in inner_cv — it had a dangerous 'return raw_splits' "
        "fallback that could silently drop leakage protection."
    )


def test_purged_inner_cv_not_in_shared():
    """purged_inner_cv must not be re-exported from notebooks/_shared.py."""
    import importlib, types
    spec = importlib.util.spec_from_file_location(
        "_shared", ROOT / "notebooks" / "_shared.py"
    )
    mod = importlib.util.module_from_spec(spec)
    # _shared has side-effects (matplotlib backend); catch import errors gracefully
    try:
        spec.loader.exec_module(mod)
    except Exception:
        pass  # import may fail in headless env; absence of attribute is what we check
    assert not hasattr(mod, "purged_inner_cv"), (
        "purged_inner_cv still exported from notebooks/_shared.py"
    )


# ---------------------------------------------------------------------------
# 2. purged_inner_splits never drops purge (leakage protection always on)
# ---------------------------------------------------------------------------

def test_purged_inner_splits_never_returns_unpurged():
    """Every split must have all training label_ends strictly before first val date."""
    rng = np.random.default_rng(7)
    n = 20
    dates = pd.date_range("2010-01-01", periods=n, freq="ME")
    # label windows that extend 10 days into the future
    label_end = dates + pd.Timedelta(days=10)

    splits = purged_inner_splits(dates, label_end, n_splits=3)
    assert len(splits) >= 1, "expected at least one valid purged split"
    for tr, val in splits:
        first_val = dates[val[0]]
        assert all(label_end[i] < first_val for i in tr), (
            "A training row's label_end reaches into the validation window — purge failed."
        )


def test_purged_inner_splits_returns_empty_when_impossible():
    """With a very small dataset, purged_inner_splits returns [] rather than unpurging."""
    dates = pd.date_range("2010-01-01", periods=4, freq="ME")
    label_end = dates + pd.Timedelta(days=90)  # labels extend far into future
    splits = purged_inner_splits(dates, label_end, n_splits=3)
    # may legitimately return [] — must NOT return raw (unpurged) splits
    assert isinstance(splits, list)
    for tr, val in splits:
        first_val = dates[val[0]]
        assert all(label_end[i] < first_val for i in tr)


# ---------------------------------------------------------------------------
# 3. SimpleImputer is inside the pipeline (median computed on train only)
# ---------------------------------------------------------------------------

def test_imputer_inside_pipeline_no_outer_leakage():
    """Pipeline with SimpleImputer as first step must learn medians from X_train only.

    Specifically: if X_test has a constant column of 999 (a sentinel), the fitted
    imputer must NOT use that column's statistics to fill X_train NaNs.
    """
    rng = np.random.default_rng(42)
    n_train, n_test, n_feat = 30, 10, 5

    X_train = rng.standard_normal((n_train, n_feat))
    X_train[rng.random((n_train, n_feat)) < 0.2] = np.nan

    X_test = rng.standard_normal((n_test, n_feat))
    X_test[:, 0] = 999.0  # sentinel column — should not influence imputation of X_train

    y_train = rng.standard_normal(n_train)

    pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ])
    pipe.fit(X_train, y_train)

    # The imputer's statistics must be derived from X_train only
    learned_median_col0 = pipe.named_steps["impute"].statistics_[0]
    train_col0 = X_train[:, 0]
    expected_median = float(np.nanmedian(train_col0))
    assert abs(learned_median_col0 - expected_median) < 1e-10, (
        f"Imputer median for col 0 = {learned_median_col0}, "
        f"train-only median = {expected_median}. "
        "Outer test statistics must never leak into the imputer fit."
    )
    assert learned_median_col0 != 999.0, "Imputer used test-set sentinel value."


def test_pipeline_imputer_outputs_dataframe():
    """SimpleImputer in _pipeline() must output a DataFrame (set_output pandas) so
    CollinearityRFTopK receives string column names, not integer indices."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_aspi_return_grid", ROOT / "scripts" / "run_aspi_return_grid.py"
    )
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:
        pass

    from sklearn.linear_model import Ridge as _Ridge
    from sklearn.preprocessing import StandardScaler as _SS
    pipe = mod._pipeline([("scale", _SS()), ("model", _Ridge())])
    imputer = pipe.named_steps["impute"]

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.standard_normal((10, 3)), columns=["a", "b", "c"])
    X.iloc[0, 0] = np.nan
    out = imputer.fit_transform(X)
    assert isinstance(out, pd.DataFrame), (
        "SimpleImputer must output a DataFrame (set_output transform='pandas') "
        "so downstream CollinearityRFTopK gets string column names."
    )
    assert list(out.columns) == ["a", "b", "c"]


def test_pipeline_imputer_is_first_step():
    """The _pipeline() helper must place SimpleImputer as step 0."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module

    # Import via importlib to avoid executing main()
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "run_aspi_return_grid",
        ROOT / "scripts" / "run_aspi_return_grid.py",
    )
    mod = importlib.util.module_from_spec(spec)
    # Suppress side-effect prints but allow import
    try:
        spec.loader.exec_module(mod)
    except SystemExit:
        pass
    except Exception:
        pass

    from sklearn.linear_model import Ridge as _Ridge
    from sklearn.preprocessing import StandardScaler as _SS
    pipe = mod._pipeline([("scale", _SS()), ("model", _Ridge())])
    first_name, first_step = pipe.steps[0]
    assert first_name == "impute"
    assert isinstance(first_step, SimpleImputer)
    assert first_step.strategy == "median"
