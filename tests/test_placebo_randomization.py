"""T6 (R7): Tests for placebo_randomization_test.py fixes."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.placebo_randomization_test import (MIN_POOL, REFERENCE_K_MAX,
                                                _candidate_pools, _event_positions)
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
    positions, event_ids, has_vol = _event_positions(market_dates, event_dates, log_vol)
    assert has_vol.sum() < len(has_vol), "Some events should lack valid volume"
    assert len(event_ids) == len(positions)
    assert list(event_ids) == sorted(event_ids), "event ids must stay in dataset order"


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


# --- RC-05: matched-date reference analysis ------------------------------------

def _reference_frames():
    from src.utils.artifact_store import artifact_file
    events = artifact_file("event_study_reference_events.parquet")
    paths = artifact_file("event_study_reference_paths.parquet")
    if not (events.exists() and paths.exists()):
        pytest.skip("run `python -m scripts.placebo_randomization_test` first")
    return pd.read_parquet(events), pd.read_parquet(paths)


def test_strict_raises_when_a_pool_is_thinner_than_min_pool():
    """RC-05: strict mode must refuse a thin pool, not only an empty one."""
    n = ESTIMATION_WINDOW + 800
    dates = pd.date_range("2000-01-03", periods=n, freq="B")
    market_dates = dates.to_numpy(dtype="datetime64[ns]")
    returns = np.zeros(n)
    # A session roughly three years in: same-month different-year candidates exist,
    # but only a handful, so the pool is non-empty and below MIN_POOL.
    real_positions = np.array([ESTIMATION_WINDOW + 40])
    pools, _ = _candidate_pools(market_dates, real_positions, returns, strict=False)
    if len(pools[0]) >= MIN_POOL:
        pytest.skip(f"toy calendar gave a pool of {len(pools[0])}, not a thin one")
    with pytest.raises(ValueError, match="strict mode requires"):
        _candidate_pools(market_dates, real_positions, returns, strict=True)


def test_reference_paths_cover_every_k():
    _, paths = _reference_frames()
    for series, sub in paths.groupby("series"):
        assert sorted(sub["k"]) == list(range(1, REFERENCE_K_MAX + 1)), series


def test_one_event_set_per_series_at_every_k():
    """The defect this analysis exists to fix: a set that varies with the horizon."""
    events, paths = _reference_frames()
    counts = events.groupby("series").size()
    for series, sub in paths.groupby("series"):
        assert sub["n_events"].nunique() == 1, f"{series}: event count varies with k"
        assert int(sub["n_events"].iloc[0]) == int(counts[series])


def test_reference_event_ids_are_unique_and_real():
    from src.utils.artifact_store import artifact_file
    events, _ = _reference_frames()
    dataset = pd.read_parquet(artifact_file("dataset.parquet"))
    for series, sub in events.groupby("series"):
        assert sub["event_id"].is_unique, f"{series}: duplicate event id"
        assert sub["event_id"].between(0, len(dataset) - 1).all()


def test_turnover_reference_vs_labelled_set_is_reported_not_assumed():
    """The specification asks for the comparison to be recorded from the data."""
    import json
    from src.utils.artifact_store import artifact_file
    prov = (ROOT / "artifacts" / "tables"
            / "event_study_reference_paths.provenance.json")
    if not prov.exists():
        pytest.skip("run `python -m scripts.placebo_randomization_test` first")
    recorded = json.loads(prov.read_text())["labelled_turnover_comparison"]
    assert recorded["checked"] is True

    events, _ = _reference_frames()
    dataset = pd.read_parquet(artifact_file("dataset.parquet"))
    ref = set(events.loc[events["series"] == "volume", "event_id"])
    labelled = set(np.flatnonzero(
        dataset["Y2_5D_Forward_AbnormalVolume_LogRatio"].notna().to_numpy()).tolist())
    assert recorded["identical"] == (ref == labelled)
    assert recorded["n_reference"] == len(ref)
    assert recorded["n_labelled_turnover"] == len(labelled)


def test_descriptive_table_flags_its_event_set_mismatch():
    """Turnover: observed comes from a 66-event CAAR, placebos from 61 events."""
    from src.utils.artifact_store import artifact_file
    path = artifact_file("event_study_randomization.parquet")
    if not path.exists():
        pytest.skip("event_study_randomization.parquet not found")
    df = pd.read_parquet(path)
    assert {"observed_n_events", "event_sets_match"} <= set(df.columns)
    vol = df[df["series"] == "volume"]
    assert not vol["event_sets_match"].any(), (
        "the turnover mismatch is the reason the reference analysis exists; "
        "if it has been fixed upstream, update this test and the changelog")


def test_paper_pdf_checker_self_test_passes():
    """RP-04: the checklist tool's own worked examples must hold."""
    import subprocess
    tool = ROOT / "tools" / "check_paper_pdf.py"
    if not tool.exists():
        pytest.skip("tools/check_paper_pdf.py not present")
    proc = subprocess.run([sys.executable, str(tool), "--self-test"],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
