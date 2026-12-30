"""Protocol Part 7,  the required final Y1 / Y3 / summary tables."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config.settings import (MARKET_RECOVERY_DAYS, Y3_DIAGNOSTIC_LABEL,
                                 Y3_REGRESSION_IS_DIAGNOSTIC)
from src.utils.artifact_store import artifact_file
ART = ROOT / "artifacts"
OUT = ROOT / "docs" / "thesis_materials"
OUT.mkdir(parents=True, exist_ok=True)


def build_y1_table() -> pd.DataFrame:
    """One row per (horizon, info_set, K, model), carrying every column Part 7 asks for."""
    metrics = pd.read_parquet(artifact_file("aspi_grid_metrics.parquet"))
    verdicts = pd.read_parquet(artifact_file("aspi_grid_verdicts.parquet"))

    base = (metrics[metrics.info_set == "baseline"]
            .pivot(index="horizon", columns="model", values="rmse"))
    # Drop the pre-computed skill_vs_zero so all reduction metrics are derived
    # consistently here (examiner change 4: emit both rmse_reduction and mse_reduction,
    # drop the ambiguous "skill" label). Primary source: aspi_grid_metrics.parquet.
    drop_cols = [c for c in ["skill_vs_zero", "rmse_improvement"] if c in metrics.columns]
    rows = metrics[metrics.info_set != "baseline"].drop(columns=drop_cols).copy()
    for b in ("naive_zero", "naive_train_mean", "market_only_expected"):
        ratio = rows["rmse"] / rows["horizon"].map(base[b])
        rows[f"rmse_reduction_vs_{b}"] = 1.0 - ratio
        rows[f"mse_reduction_vs_{b}"] = 1.0 - ratio ** 2

    primary = verdicts[verdicts.baseline == "market_only_expected"].set_index(
        ["horizon", "info_set", "k", "model"])
    rows = rows.set_index(["horizon", "info_set", "k", "model"])
    rows["bootstrap_delta"] = primary["delta_rmse"]
    rows["CI_low"] = primary["ci_low"]
    rows["CI_high"] = primary["ci_high"]
    rows["Holm_p"] = primary["p_holm"]
    rows["significant_single_test"] = primary["boot_beats"]
    rows["significant_after_adjustment"] = primary["holm_significant"]
    rows["verdict"] = primary["verdict"]
    rows["source_artifact"] = "aspi_grid_metrics.parquet"
    return rows.reset_index().rename(columns={
        "rmse": "RMSE", "mae": "MAE", "pooled_r2": "R2",
    })[["horizon", "info_set", "k", "model", "n", "RMSE", "MAE", "R2",
        "rmse_reduction_vs_naive_zero", "mse_reduction_vs_naive_zero",
        "rmse_reduction_vs_naive_train_mean", "mse_reduction_vs_naive_train_mean",
        "rmse_reduction_vs_market_only_expected", "mse_reduction_vs_market_only_expected",
        "bootstrap_delta", "CI_low", "CI_high", "Holm_p",
        "significant_single_test", "significant_after_adjustment", "verdict",
        "source_artifact"]]


def build_y3_table() -> pd.DataFrame:
    m = pd.read_parquet(artifact_file("landmark_recovery_metrics.parquet"))
    cal = pd.read_parquet(artifact_file("landmark_recovery_calibration.parquet"))
    worst_gap = (cal.assign(g=cal["calibration_gap"].abs())
                    .groupby("model")["g"].max().rename("max_abs_calibration_gap"))
    m = m.merge(worst_gap, left_on="model", right_index=True, how="left")
    m["C_index_CI"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi
                       in zip(m["c_index_ci_low"], m["c_index_ci_high"])]
    out = m.rename(columns={
        "c_index": "C_index", "ibs_10_90": "Integrated_Brier_Score",
        "median_abs_error_uncensored": "Median_abs_error_uncensored",
        "mae_uncensored": "MAE_uncensored_diagnostic",
        "rmse_uncensored": "RMSE_uncensored_diagnostic",
    })
    # The censoring-aware columns are the result; the point errors are kept only over the
    # genuinely observed recoveries and are named so no reader can mistake them (T3).
    out.insert(1, "result_class", "primary (censoring-aware survival)")
    out["source_artifact"] = "landmark_recovery_metrics.parquet"
    return out[["model", "result_class", "n", "n_recovered", "n_censored", "C_index",
                "C_index_CI", "Integrated_Brier_Score", "Median_abs_error_uncensored",
                "MAE_uncensored_diagnostic", "RMSE_uncensored_diagnostic",
                "max_abs_calibration_gap", "p_holm", "holm_significant", "verdict",
                "source_artifact"]]


def build_y3_regression_diagnostic() -> pd.DataFrame:
    """The ordinary-regression fit of the recovery target, every row labelled.

    Squared error is not defined for a right-censored duration, so these numbers are a
    disclosed diagnostic of the distortion that treating censored observations as exact
    introduces. They are retained for comparability with the existing literature and are
    never the result (T3, docs/audit.md Part 8.5).
    """
    verdicts = pd.read_parquet(artifact_file("verdict_table.parquet"))
    rows = verdicts[verdicts["target"] == MARKET_RECOVERY_DAYS].copy()
    rows.insert(1, "result_class", Y3_DIAGNOSTIC_LABEL)
    rows.insert(2, "censoring_aware", False)
    rows = rows.rename(columns={"rmse_model": "RMSE_model_diagnostic",
                                "rmse_baseline": "RMSE_baseline_diagnostic",
                                "delta_rmse": "delta_RMSE_diagnostic"})
    rows["source_artifact"] = "verdict_table.parquet"
    rows["specification"] = "unpartitioned full-feature"
    return rows[["target", "result_class", "censoring_aware", "model", "baseline", "n",
                 "RMSE_model_diagnostic", "RMSE_baseline_diagnostic",
                 "delta_RMSE_diagnostic", "ci_low", "ci_high", "p_holm",
                 "holm_significant", "verdict", "source_artifact", "specification"]]


def _md(df, floats=4):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].round(floats)
    header = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "|".join(["---"] * len(d.columns)) + "|"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |"
            for row in d.itertuples(index=False)]
    return "\n".join([header, sep, *body])


def main():
    y1 = build_y1_table()
    y1.to_csv(OUT / "final_table_aspi.csv", index=False)
    y3 = build_y3_table()
    y3.to_csv(OUT / "final_table_recovery.csv", index=False)
    assert Y3_REGRESSION_IS_DIAGNOSTIC, "T3: the Y3 regression is a diagnostic, not a result"
    y3_diagnostic = build_y3_regression_diagnostic()
    y3_diagnostic.to_csv(OUT / "final_table_recovery_regression_diagnostic.csv", index=False)

    # Headline extract: the best configuration (lowest RMSE) per horizon x information set.
    best = (y1.sort_values("RMSE").groupby(["horizon", "info_set"], as_index=False).first()
              .sort_values(["horizon", "info_set"]))
    direction = pd.read_parquet(artifact_file("aspi_direction_metrics.parquet"))
    cats = pd.read_parquet(artifact_file("landmark_recovery_category_metrics.parquet")).sort_values(
        "roc_auc", ascending=False)

    text = [
        "## Y1 final table (best configuration per horizon x information set)\n",
        _md(best.drop(columns=["verdict"])),
        "\n\nFull 240-row grid: `docs/thesis_materials/final_table_aspi.csv`.\n",
        "\n## Y1 direction analysis (secondary, a different question)\n",
        _md(direction),
        "\n\n## Y3 final table (PRIMARY: censoring-aware survival)\n",
        _md(y3),
        f"\n\n## Y3 ordinary regression ({Y3_DIAGNOSTIC_LABEL.upper()}, NOT the result)\n",
        "\nSquared error is not defined for a right-censored duration. These rows are\n"
        "retained for comparability with the existing literature and are a diagnostic of\n"
        "the distortion that treating a censored observation as exact introduces.\n\n",
        _md(y3_diagnostic),
        "\n\n## Y3 recovery category `recovery <= 20 trading days`\n",
        _md(cats),
    ]
    # The markdown is printed rather than written to a file: docs/results.md already
    # carries these tables inline, and a second copy on disk would drift from it.
    print(chr(10).join(text))
    print(f"wrote {OUT/'final_table_aspi.csv'} ({len(y1)} rows), "
          f"{OUT/'final_table_recovery.csv'} ({len(y3)} rows), "
          f"{OUT/'final_table_recovery_regression_diagnostic.csv'} "
          f"({len(y3_diagnostic)} rows, all labelled diagnostic)")
    print(f"Y1 configurations significant on a single test: "
          f"{int(y1['significant_single_test'].sum())} / {len(y1)}")
    print(f"Y3 models with a C-index CI excluding 0.5: "
          f"{int((pd.read_parquet(artifact_file('landmark_recovery_metrics.parquet'))['c_index_beats_chance']).sum())}")


if __name__ == "__main__":
    main()
