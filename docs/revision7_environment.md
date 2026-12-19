# Revision 7 Environment

Generated: 2026-12-19  
Branch: revision7-fixes (from tag v1.4-revision6, commit 709c584)

## System

| Item | Value |
|------|-------|
| OS | Windows-11-10.0.26200-SP0 |
| Python | 3.12.10 (MSC v.1943 64-bit) |

## Packages

| Package | Version |
|---------|---------|
| numpy | 2.2.6 |
| pandas | 2.2.2 |
| scikit-learn | 1.9.1 |
| scipy | 1.14.1 |
| statsmodels | 0.14.4 |
| xgboost | 3.4.1 |
| lifelines | 0.30.3 |
| matplotlib | 3.9.2 |

## Baseline Verification (T0)

SHA-256 hashes verified against F9:

| File | Status |
|------|--------|
| artifacts/tables/dataset.parquet | OK — 1dca8c78... |
| artifacts/tables/aspi_direction_predictions.parquet | OK — 0894b423... |
| artifacts/tables/recovery_grid_predictions.parquet | OK — e306fbf0... |
| artifacts/tables/prediction_ledger.parquet | OK — fb32b7a8... |

Ledger vs grid mismatch baseline: **150 / 465 specs** differ (abs RMSE diff > 1e-6).  
Saved to: artifacts/tables/r7_baseline_ledger_vs_grid.csv
