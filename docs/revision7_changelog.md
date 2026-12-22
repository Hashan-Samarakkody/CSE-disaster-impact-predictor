# Revision 7 Changelog

**Date:** 2026-12-20  
**Branch:** `revision7-fixes` → merged to `main` at commit `f7a45a9`  
**Examiner:** Prof. Zari Rachev (mentoring report 2026-11-20)  
**Tag:** `v1.5-revision7`

All changes address required corrections from the examiner's report (items A1–A10, A9).
No new models, features, horizons, or grids were added (R3).
No numbers were edited by hand; all values were regenerated from code (R2).
No .pdf or .docx files were modified (R4).

---

## T0 + T1 — Verify hashes and rebuild prediction ledger

**Examiner item:** A1  
**Commit:** `65095ea`  
**Files changed:** `scripts/build_prediction_ledger.py`, `tests/test_ledger_reconciliation.py`, `docs/revision7_environment.md`, `artifacts/tables/ledger_reconciliation.csv`, `artifacts/tables/r7_baseline_ledger_vs_grid.csv`

**What changed:**

Before R7, the prediction ledger was built by unpickling trained estimators and re-predicting. The examiner found 150/465 RMSE values differed between the ledger and the grid-metrics table, with the principal ridge h=5 real-time k=10 specification showing a sign reversal in improvement (ledger: +0.093 vs grid: −0.104).

The ledger rebuild was rewritten to:
- Derive predictions directly from `aspi_grid_predictions.parquet` (the canonical grid export), never from pickled models
- Add provenance columns: `code_commit`, `run_id`, `data_hash`
- Reject duplicate (event_id, model, horizon, info_set, k, fold) keys
- Run `_reconcile_against_grid()` on every build, raising if any RMSE diff > 1e-6

**Before → after:**
- Ledger/grid mismatches: 150/465 → 0/470
- Ridge h=5 real_time k=10 RMSE: ledger 2.776085 → grid 2.972923 (pre-T7); after T7 grid rerun: 2.771053
- Pickle dependency: removed

---

## T2 — Fix direction permutation test

**Examiner item:** A2  
**Commit:** `f585d8b`  
**Files changed:** `scripts/run_direction_permutation_test.py`, `tests/test_direction_permutation.py`

**What changed:**

Before R7, the permutation test used `seed + hash(key)` for per-specification seeds, which is not stable across Python processes (string hashing is randomized). The full-refit routine shuffled individual labels with `rng.permutation(all_lab)` rather than preserving complete episode vectors.

Fixed to:
- Stable seed per specification: `int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) + base_seed`
- Episode-level permutation: 40 events form 38 fourteen-day episodes; whole episode vectors are permuted, not individual labels
- Output columns added: `exceedance_count`, `mc_se` (Monte Carlo SE), `seed_used`
- Rank-based p-value with plus-one convention: `(1 + #{|b| ≥ |obs|}) / (1 + B)`

**Before → after:**
- Seed method: `seed + hash(key)` → SHA-256 digest
- Permutation unit: individual label → complete episode vector (38 episodes)
- Reported p-value: included plus-one convention explicitly

---

## T3 — Fix calibration slope (OLS → Logit)

**Examiner item:** A3  
**Commit:** `09ca534`  
**Files changed:** `scripts/build_direction_predictions.py`, `tests/test_calibration_slope.py`

**What changed:**

The function `_calibration_slope` previously called `scipy.stats.linregress(logit(p), y_true)` — ordinary least squares of a binary outcome on predicted log-odds. The examiner noted this is not logistic recalibration and cannot be interpreted against the ideal slope of 1.

Replaced with `statsmodels.api.sm.Logit(y, [intercept, logit(p)]).fit()`, which fits `logit Pr(Y=1) = a + b·logit(p)` by maximum likelihood.

**Before → after (h=10 logistic, pooled):**
- OLS slope: 0.086 → Logit slope: 0.464
- OLS intercept: (not meaningful) → Logit intercept: 0.562

The OLS value 0.086 is reproduced by the examiner's independent audit and confirmed as the pre-fix value. The logistic values 0.464/0.562 are confirmed by the independent audit (`mentoring_audit.py`).

---

## T4 — Fix integrated Brier score (trapezoidal, training-fold G, no floor)

**Examiner item:** A6  
**Commit:** `a12bfa2`  
**Files changed:** `src/evaluation/survival_metrics.py`, `scripts/run_recovery_survival_grid.py`, `tests/test_survival_metrics_r7.py`

**What changed:**

Before R7, `integrated_brier_score` averaged per-time Brier scores with equal weights across unequally spaced times (10, 20, 30, 60, 90 sessions), applied a 1e-3 floor to censoring probabilities G, and estimated G from pooled held-out outcomes.

Fixed to:
- Trapezoidal integration: `np.trapezoid(scores, times) / (t_max - t_min)`
- G estimated from training folds only (passed as `train_durations`, `train_event_observed`)
- No censoring floor; times with G=0 contribute NaN (excluded from integration)
- Output includes `n_contributing`, `times_used`, `brier_by_time`
- `km_censoring_survival` renamed public; left-limit `t − 1e-9` used for G evaluation

**Before → after (from examiner's independent audit):**
- KM baseline IBS: arithmetic 0.2076 → trapezoidal 0.2033
- Two-stage lognormal k=20 IBS: arithmetic 0.3376 → trapezoidal 0.3312

---

## T5 — Recovery estimand (BLOCKED)

**Examiner item:** A4, A5  
**Status:** Not resolved — pending supervisor decision

The examiner identified three options for the recovery endpoint. No code changes were made to `run_recovery_survival_grid.py` or recovery label construction. The supervisor must choose between:
- Option 1: Landmark (drawdown events only, drawdown-to-recovery clock)
- Option 2: Two separate questions (drawdown probability + conditional recovery)
- Option 3: State-at-horizon (binary outcome, below/above baseline at fixed horizon)

The examiner's `recovery_label` reference implementation is in the mentoring package.

---

## T6 — Fix placebo randomization test

**Examiner item:** A7  
**Commit:** `5262850`  
**Files changed:** `scripts/placebo_randomization_test.py`, `tests/test_placebo_randomization.py`

**What changed:**

Before R7:
- Minimum estimation window: 50 observations (mismatched with main event study's 60)
- Used `nanmean`, allowing different contributing events across return and volume comparisons
- Relaxation fallbacks were undocumented
- Rank-based p-value convention not stated

Fixed to:
- `MIN_ESTIMATION_ROWS = 60` imported from `src.targets.abnormal_returns` (matches main study)
- Separate fixed event sets: 66 events for return comparison, 74 events for volume comparison
- Relaxation log recorded in provenance JSON
- Rank-based p-value with explicit plus-one: `(1 + #{|b| ≥ |obs|}) / (1 + B)`
- `--strict` flag: fails if any pool requires relaxation

**Before → after:**
- Minimum estimation rows: 50 → 60
- Event set for return: variable (nanmean) → fixed 66-event set
- Event set for volume: variable → fixed 74-event set

---

## T7 — Move imputation inside pipeline

**Examiner item:** A9  
**Commits:** `23dc447`, `f738e2a`, `200c308`  
**Files changed:** `scripts/run_aspi_return_grid.py`, `src/training/inner_cv.py`, `notebooks/_shared.py`, `tests/test_t7_imputation.py`

**What changed:**

Before R7, `median_impute_from_train` was applied using the full outer training set before inner cross-validation. This exposed each inner validation fold's covariate distribution to the imputation statistics of the full outer training set — a form of preprocessing leakage into inner CV.

Additionally, `purged_inner_cv()` in `src/training/inner_cv.py` had a silent fallback: if purging yielded no valid splits, it returned the raw (unpurged) splits rather than raising or returning `[]`.

Fixed to:
- `SimpleImputer(strategy='median', keep_empty_features=True)` added as first step of `_pipeline()`, with `set_output(transform='pandas')` to preserve DataFrame column names for `CollinearityRFTopK`
- `purged_inner_cv()` deleted; only `purged_inner_splits()` remains (returns `[]` on failure, never unpurges)
- Stability selector uses locally imputed `X_tr` before `CollinearityRFTopK.fit()`
- `purged_inner_cv` removed from `notebooks/_shared.py` `__all__`

Grid was rerun after the fix. All 20 folds completed; 18,800 prediction rows written; ledger rebuilt with 0/470 mismatches.

**Before → after (ridge h=5 real_time k=10 RMSE):**
- Pre-T7: 2.972923 (outer-fold imputation)
- Post-T7: 2.771053 (inner-fold imputation, correct)

---

## T8 — Label overlap diagnostic

**Examiner item:** A10  
**Commit:** `0352d2b`  
**Files changed:** `scripts/compute_label_overlap.py`, `artifacts/tables/r7_label_overlap.parquet`, `artifacts/tables/r7_label_overlap.provenance.json`

**What changed:**

Added `compute_label_overlap.py` using union-find connected components to diagnose label-window overlap among the 40 held-out events (rows 30–69 of the dataset).

**Results (confirmed by independent audit):**

| Endpoint | Connected components | Largest component |
|---|---|---|
| Y1 5-session horizon end | 39 | 2 |
| Y1 10-session horizon end | 38 | 2 |
| Y3 recovery label end | 33 | 3 |

These counts describe direct temporal overlap only. They do not establish independence across components in a common market index or eliminate regime dependence.

---

## Tests

All 259 tests pass, 2 skipped, after all R7 changes. The 2 skipped tests require artifact regeneration from pre-R7 runs (pre-declared skip conditions, not failures).
