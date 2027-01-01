"""Build prediction_ledger.parquet — full per-event prediction log.

Rebuilt from aspi_grid_predictions.parquet (authoritative) and
landmark_recovery_predictions.parquet. No pickle files are loaded (R7).
Train-fold indices are derived from the walk-forward constants used by
run_aspi_return_grid.py: sliding window, train=30, test=10, step=10.

After building, a reconciliation check verifies that RMSE recomputed from
the ledger matches aspi_grid_metrics.parquet within 1e-6. Any mismatch
causes a hard error.
"""

from __future__ import annotations

import hashlib
import subprocess
import uuid
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.evaluation.verification import build_episode_ids
from src.utils.artifact_store import artifact_file, save_frame

TRAIN_WINDOW = 30
TEST_WINDOW = 10
STEP = 10
TEST_WINDOW = 10


def _fold_train_indices(fold: int) -> np.ndarray:
    """Sliding walk-forward train indices for a given fold (0-indexed)."""
    train_start = fold * STEP
    train_end = train_start + TRAIN_WINDOW
    return np.arange(train_start, train_end)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()[:12]
    except Exception:
        return "unknown"


def _file_sha256(path) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    run_id = str(uuid.uuid4())
    code_commit = _git_commit()
    run_ts = datetime.now(timezone.utc).isoformat()

    dataset = pd.read_parquet(artifact_file("dataset.parquet"))
    data_hash = _file_sha256(artifact_file("dataset.parquet"))
    event_dates = pd.to_datetime(dataset["event_date"])
    n_events = len(dataset)

    episode_ids = build_episode_ids(event_dates, gap_days=14)

    event_meta = dataset[["event_date", "disaster_type", "date_is_exact"]].copy()
    event_meta["episode_id"] = episode_ids
    event_meta["event_id"] = np.arange(n_events)
    event_meta["event_date"] = pd.to_datetime(event_meta["event_date"])

    # --- Y1 from aspi_grid_predictions ---
    gp = pd.read_parquet(artifact_file("aspi_grid_predictions.parquet"))

    rows_y1 = []
    for _, pred_row in gp.iterrows():
        row_idx = int(pred_row["row"])
        if row_idx >= n_events:
            continue

        meta = event_meta.iloc[row_idx]
        horizon = int(pred_row["horizon"])
        info_set = str(pred_row["info_set"])
        k = int(pred_row["k"])
        fold = int(pred_row["fold"])
        model = str(pred_row["model"])
        y_true = float(pred_row["y_true"])
        y_pred = float(pred_row["y_pred"])

        target = f"Y1_ASPI_{horizon}D_Forward_LogReturn_Pct"

        # Derive train indices from fold structure (no pickle)
        train_idx = _fold_train_indices(fold)
        y1_col = target if target in dataset.columns else "Y1_ASPI_5D_Forward_LogReturn_Pct"
        if y1_col in dataset.columns:
            train_vals = dataset[y1_col].iloc[train_idx].dropna()
            bench_train_mean = float(train_vals.mean()) if len(train_vals) > 0 else float("nan")
            bench_train_median = float(train_vals.median()) if len(train_vals) > 0 else float("nan")
        else:
            bench_train_mean = float("nan")
            bench_train_median = float("nan")

        horizon_end_col = f"Y1_{horizon}D_horizon_end_date" if horizon != 5 else "Y1_horizon_end_date"
        if horizon_end_col in dataset.columns:
            outcome_resolution_date = dataset[horizon_end_col].iloc[row_idx]
        else:
            outcome_resolution_date = pd.NaT

        rows_y1.append({
            "event_id": row_idx,
            "event_date": meta["event_date"],
            "disaster_type": meta["disaster_type"],
            "date_is_exact": meta["date_is_exact"],
            "episode_id": int(meta["episode_id"]),
            "horizon": horizon,
            "info_set": info_set,
            "k": k,
            "fold": fold,
            "target": target,
            "model": model,
            "y_true": y_true,
            "y_pred": y_pred,
            "bench_zero": 0.0,
            "bench_train_mean": bench_train_mean,
            "bench_train_median": bench_train_median,
            "outcome_resolution_date": outcome_resolution_date,
            "code_commit": code_commit,
            "run_id": run_id,
            "data_hash": data_hash,
        })

    df_y1 = pd.DataFrame(rows_y1)

    # --- Y3 from landmark_recovery_predictions ---
    rgp = pd.read_parquet(artifact_file("landmark_recovery_predictions.parquet"))

    rows_y3 = []
    for _, pred_row in rgp.iterrows():
        row_idx = int(pred_row["row"])
        if row_idx >= n_events:
            continue

        meta = event_meta.iloc[row_idx]
        fold = int(pred_row["fold"])
        model = str(pred_row["model"])

        train_idx = _fold_train_indices(fold)
        y3_col = "Y3_ASPI_Recovery_Time"
        if y3_col in dataset.columns:
            train_vals = dataset[y3_col].iloc[train_idx].dropna()
            bench_train_mean_y3 = float(train_vals.mean()) if len(train_vals) > 0 else float("nan")
            bench_train_median_y3 = float(train_vals.median()) if len(train_vals) > 0 else float("nan")
        else:
            bench_train_mean_y3 = float("nan")
            bench_train_median_y3 = float("nan")

        if "Y3_label_end_date" in dataset.columns:
            outcome_resolution_date = dataset["Y3_label_end_date"].iloc[row_idx]
        else:
            outcome_resolution_date = pd.NaT

        rows_y3.append({
            "event_id": row_idx,
            "event_date": meta["event_date"],
            "disaster_type": meta["disaster_type"],
            "date_is_exact": meta["date_is_exact"],
            "episode_id": int(meta["episode_id"]),
            "horizon": 90,
            "info_set": "ex_post",
            "k": 20,
            "fold": fold,
            "target": "Y3_ASPI_Recovery_Time",
            "model": model,
            "y_true": float(pred_row["duration"]),
            "y_pred": float(pred_row["pred_median"]),
            "bench_zero": float("nan"),
            "bench_train_mean": bench_train_mean_y3,
            "bench_train_median": bench_train_median_y3,
            "outcome_resolution_date": outcome_resolution_date,
            "code_commit": code_commit,
            "run_id": run_id,
            "data_hash": data_hash,
        })

    df_y3 = pd.DataFrame(rows_y3)

    # --- Y2 from the one-off pickle export (RC-09) ---
    # Y2 models cannot be refitted here: no driver script survives, the recorded
    # hyperparameters cover only the Y1 grid, and no per-event predictions exist outside
    # results_regression.pkl. tools/extract_y2_predictions.py lifted the arrays out once,
    # under the scikit-learn version that wrote them; this reads the parquet, not a pickle.
    rows_y2 = []
    y2_export = artifact_file("legacy_pickle_predictions.parquet")
    y2_col = "Y2_5D_Forward_AbnormalVolume_LogRatio"
    if y2_export.exists() and y2_col in dataset.columns:
        export = pd.read_parquet(y2_export)
        export = export[export["target"] == y2_col]
        labelled = dataset[y2_col].notna().to_numpy()

        # Position within a fold indexes the labelled test events of that fold, in order.
        n_folds = (n_events - TRAIN_WINDOW + STEP - 1) // STEP
        fold_rows: dict[int, list[int]] = {}
        for fold in range(n_folds):
            start = fold * STEP + TRAIN_WINDOW
            test_idx = np.arange(start, min(start + TEST_WINDOW, n_events))
            fold_rows[fold] = [int(i) for i in test_idx if labelled[i]]

        # The export's fold label cannot be trusted. Models that store no fold id, such
        # as stacked, were relabelled from zero during extraction, so their label 0 is
        # whichever fold they actually started at. The true fold is identified by
        # matching the stored truths against each fold's labelled outcomes: the values
        # are distinct enough that exactly one fold can match, and a model landing on
        # none is an error rather than something to guess at.
        resolved: dict[tuple[str, int], int] = {}
        for (model, label), group in export.groupby(["model", "fold"]):
            truths = group.sort_values("position_in_fold")["y_true"].to_numpy(float)
            matches = [f for f, idx in fold_rows.items()
                       if len(idx) == len(truths)
                       and np.allclose(dataset[y2_col].iloc[idx].to_numpy(float),
                                       truths, rtol=0, atol=1e-9)]
            if len(matches) != 1:
                raise ValueError(
                    f"Y2 export: {model} fold label {label} matches {len(matches)} folds "
                    f"({matches}); the export no longer lines up with the dataset")
            resolved[(str(model), int(label))] = matches[0]

        relabelled = sorted({m for (m, lab), f in resolved.items() if lab != f})
        if relabelled:
            print(f"  Y2: fold labels corrected for {relabelled} "
                  "(stored without fold ids, relabelled from zero at extraction)")

        for _, pred_row in export.iterrows():
            label = int(pred_row["fold"])
            fold = resolved[(str(pred_row["model"]), label)]
            position = int(pred_row["position_in_fold"])
            row_idx = fold_rows[fold][position]
            meta = event_meta.iloc[row_idx]

            y_true = float(pred_row["y_true"])
            expected = float(dataset[y2_col].iloc[row_idx])
            if not np.isclose(y_true, expected, rtol=0, atol=1e-9):
                raise ValueError(
                    f"Y2 export row {row_idx}: stored truth {y_true} does not match "
                    f"dataset {expected}; the mapping is wrong, not the data")

            train_idx = _fold_train_indices(fold)
            train_vals = dataset[y2_col].iloc[train_idx].dropna()
            rows_y2.append({
                "event_id": row_idx,
                "event_date": meta["event_date"],
                "disaster_type": meta["disaster_type"],
                "date_is_exact": meta["date_is_exact"],
                "episode_id": int(meta["episode_id"]),
                "horizon": 5,
                "info_set": "ex_post",
                "k": 10,
                "fold": fold,
                "target": y2_col,
                "model": str(pred_row["model"]),
                "y_true": y_true,
                "y_pred": float(pred_row["y_pred"]),
                "bench_zero": 0.0,
                "bench_train_mean": float(train_vals.mean()) if len(train_vals) else float("nan"),
                "bench_train_median": float(train_vals.median()) if len(train_vals) else float("nan"),
                "outcome_resolution_date": (
                    dataset["Y2_horizon_end_date"].iloc[row_idx]
                    if "Y2_horizon_end_date" in dataset.columns else pd.NaT),
                "code_commit": code_commit,
                "run_id": run_id,
                "data_hash": data_hash,
            })
    else:
        print("NOTE: y2_pickle_export.parquet absent; the ledger will not cover Y2. "
              "Run tools/extract_legacy_predictions.py in .venv-extract to produce it.")

    df_y2 = pd.DataFrame(rows_y2)

    df = pd.concat([df_y1, df_y2, df_y3], ignore_index=True)
    df["event_date"] = pd.to_datetime(df["event_date"])

    cols = [
        "event_id", "event_date", "disaster_type", "date_is_exact", "episode_id",
        "horizon", "info_set", "k", "fold", "target", "model",
        "y_true", "y_pred", "bench_zero", "bench_train_mean", "bench_train_median",
        "outcome_resolution_date", "code_commit", "run_id", "data_hash",
    ]
    df = df[cols]

    # --- Reconciliation: verify RMSE matches aspi_grid_metrics within 1e-6 ---
    _reconcile_against_grid(df)

    save_frame(df, "prediction_ledger",
               note=f"Full prediction log rebuilt {run_ts}. Y1 from aspi_grid_predictions; "
                    f"Y3 from landmark_recovery_predictions; Y2 from "
                    f"legacy_pickle_predictions.parquet. No pickle is read here. "
                    f"code_commit={code_commit} run_id={run_id} data_hash={data_hash[:16]}. "
                    f"Reconciliation: 0 mismatches confirmed.")


def _reconcile_against_grid(ledger: pd.DataFrame) -> None:
    """Recompute RMSE from ledger and compare to aspi_grid_metrics. Raise on mismatch."""
    grid = pd.read_parquet(artifact_file("aspi_grid_metrics.parquet"))
    keys = ["horizon", "info_set", "k", "model"]

    # Y1 only. Y3 has no grid, and Y2 shares horizon 5 / ex_post / k=10 with the Y1
    # grid specs, so selecting by "not Y3" would silently pool two different targets.
    y1 = ledger[ledger["target"].str.startswith("Y1_")]
    rows = []
    mismatches = []

    for grp_keys, grp in y1.groupby(keys):
        h, info, k, model = grp_keys
        rmse_ledger = float(np.sqrt(np.mean((grp["y_true"] - grp["y_pred"]) ** 2)))
        grid_row = grid[
            (grid["horizon"] == h) & (grid["info_set"] == info) &
            (grid["k"] == k) & (grid["model"] == model)
        ]
        if len(grid_row) == 0:
            rows.append({"horizon": h, "info_set": info, "k": k, "model": model,
                         "rmse_ledger": rmse_ledger, "rmse_grid": float("nan"),
                         "diff": float("nan"), "status": "GRID_MISSING"})
            continue
        rmse_grid = float(grid_row["rmse"].iloc[0])
        diff = abs(rmse_ledger - rmse_grid)
        status = "OK" if diff <= 1e-6 else "MISMATCH"
        rows.append({"horizon": h, "info_set": info, "k": k, "model": model,
                     "rmse_ledger": rmse_ledger, "rmse_grid": rmse_grid,
                     "diff": diff, "status": status})
        if status == "MISMATCH":
            mismatches.append((h, info, k, model, rmse_ledger, rmse_grid, diff))

    rec_df = pd.DataFrame(rows)
    rec_df.to_csv(artifact_file("ledger_reconciliation.csv"), index=False)
    print(f"Reconciliation: {len(rows)} specs checked, {len(mismatches)} mismatches")

    if mismatches:
        lines = [f"  {h} {info} k={k} {model}: ledger={rl:.6f} grid={rg:.6f} diff={d:.2e}"
                 for h, info, k, model, rl, rg, d in mismatches[:10]]
        raise AssertionError(
            f"Ledger RMSE mismatch with grid metrics — {len(mismatches)} spec(s):\n"
            + "\n".join(lines)
        )
    print("Reconciliation passed: 0 mismatches.")


if __name__ == "__main__":
    main()
