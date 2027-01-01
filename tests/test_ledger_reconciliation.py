"""T1 (R7): Verify prediction_ledger.parquet matches aspi_grid_metrics.parquet."""

import numpy as np
import pandas as pd
import pytest

from src.utils.artifact_store import artifact_file


def test_ledger_rmse_matches_grid():
    """RMSE recomputed from ledger must match grid metrics within 1e-6 for all Y1 specs."""
    ledger = pd.read_parquet(artifact_file("prediction_ledger.parquet"))
    grid = pd.read_parquet(artifact_file("aspi_grid_metrics.parquet"))

    # Y1 only. Y3 has no grid, and Y2 shares horizon 5 / ex_post / k=10 with Y1 grid
    # specs, so "not Y3" would pool two different targets under one spec key.
    y1 = ledger[ledger["target"].str.startswith("Y1_")]
    keys = ["horizon", "info_set", "k", "model"]

    mismatches = []
    for grp_keys, grp in y1.groupby(keys):
        h, info, k, model = grp_keys
        rmse_ledger = float(np.sqrt(np.mean((grp["y_true"] - grp["y_pred"]) ** 2)))
        grid_row = grid[
            (grid["horizon"] == h) & (grid["info_set"] == info) &
            (grid["k"] == k) & (grid["model"] == model)
        ]
        if len(grid_row) == 0:
            continue
        rmse_grid = float(grid_row["rmse"].iloc[0])
        if abs(rmse_ledger - rmse_grid) > 1e-6:
            mismatches.append((h, info, k, model, rmse_ledger, rmse_grid))

    assert len(mismatches) == 0, (
        f"{len(mismatches)} RMSE mismatch(es) between ledger and grid metrics:\n"
        + "\n".join(f"  {h} {info} k={k} {m}: {rl:.6f} vs {rg:.6f}"
                    for h, info, k, m, rl, rg in mismatches[:5])
    )


def test_ridge_5session_realtime_k10_rmse():
    """Spot check: ridge, h=5, real_time, k=10 RMSE must be 2.771053 (R7-T7 grid with
    imputation inside pipeline). Value changed from 2.972923 (pre-T7) because SimpleImputer
    is now fitted on each inner training split rather than on the outer training fold."""
    grid = pd.read_parquet(artifact_file("aspi_grid_metrics.parquet"))
    row = grid[
        (grid["horizon"] == 5) & (grid["info_set"] == "real_time") &
        (grid["k"] == 10) & (grid["model"] == "ridge")
    ]
    assert len(row) == 1, "Missing spec: ridge h=5 real_time k=10"
    assert abs(float(row["rmse"].iloc[0]) - 2.771053) < 1e-4, (
        f"Expected RMSE 2.771053, got {float(row['rmse'].iloc[0]):.6f}"
    )


def test_ledger_has_provenance_columns():
    """Rebuilt ledger must carry code_commit, run_id, data_hash columns."""
    ledger = pd.read_parquet(artifact_file("prediction_ledger.parquet"))
    for col in ("code_commit", "run_id", "data_hash"):
        assert col in ledger.columns, f"Missing provenance column: {col}"
    assert ledger["code_commit"].notna().all()
    assert ledger["run_id"].notna().all()
    assert ledger["data_hash"].notna().all()


def test_ledger_row_count():
    """Ledger must have more rows than the 465-spec grid (Y3 rows add more)."""
    ledger = pd.read_parquet(artifact_file("prediction_ledger.parquet"))
    assert len(ledger) > 10000, f"Suspiciously few rows: {len(ledger)}"
