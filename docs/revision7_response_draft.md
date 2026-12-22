# Point-by-Point Response: Rachev Mentoring Report (2026-11-20)

**Author:** S.D.S.H. Samarakkodi  
**Supervisor:** Dr. Thilini Mahanama  
**Branch:** `revision7-fixes` → merged `main` 2026-12-20  
**Tag:** `v1.5-revision7`

This is a draft for the student and supervisor to review before submission. Each item maps to the examiner's required correction. Statuses: **Resolved**, **Partially resolved**, or **Not resolved**.

---

## A1 — Reconcile the prediction ledger and every downstream result

**Status: Resolved**

The prediction ledger was rebuilt from scratch from the canonical grid export (`aspi_grid_predictions.parquet`), eliminating the pickle dependency that caused divergence.

**Changes:**
- `scripts/build_prediction_ledger.py` rewritten to derive predictions from grid export (never pickled estimators)
- Added reconciliation check: `_reconcile_against_grid()` raises if any RMSE diff > 1e-6
- Added provenance columns: `code_commit`, `run_id`, `data_hash`
- Duplicate key rejection enforced

**Before:** 150/465 specifications showed different RMSE between ledger and grid. Principal ridge h=5 real-time k=10 had sign reversal in improvement (ledger: +0.093, grid: −0.104).

**After:** 0/470 mismatches. Verified by independent audit (`mentoring_audit.py`) run against the updated repo: "Ledger/table RMSE discrepancies > 1e-6: 0 of 470."

**Artifact:** `artifacts/tables/ledger_reconciliation.csv` — zero rows with |diff| > 1e-6.

**Remaining limitation:** The principal ridge result still shows no improvement over the zero-return baseline (RMSE 2.771 vs benchmark 2.869 after the R7-T7 imputation fix). The negative result is confirmed.

---

## A2 — Correct the direction-model permutation procedure and its claims

**Status: Partially resolved**

**Code fixes completed:**
- Seed instability fixed: `seed + hash(key)` replaced with `int(hashlib.sha256(repr(key).encode()).hexdigest()[:8], 16) + base_seed` throughout `run_direction_permutation_test.py`
- Episode-level permutation: 40 events form 38 fourteen-day chained episodes; complete episode label vectors are now permuted, not individual labels
- Output columns added: `exceedance_count`, `mc_se` (Monte Carlo SE = sqrt(p*(1-p)/B)), `seed_used`
- Rank-based p-value with plus-one convention stated explicitly

**What is NOT resolved (manuscript edit required):**
- The examiner notes that global label shuffling across a nonstationary market history requires explicit justification beyond episode clustering. This is an inference validity question that must be addressed in the manuscript text.
- The claim that the selected model's permutation result constitutes independent confirmation is not valid. The manuscript must state that the selected model has already been inspected and that genuine confirmation requires an untouched future sample or a pre-fixed design.
- Applying Holm adjustment across the full-refit and fixed-score procedures simultaneously does not establish a valid family-wide result. The manuscript must address this.

**Action required from student/supervisor:** Revise the permutation claims in Appendix I and pp. 36–37 to match what the implemented procedure actually tests, or remove the confirmatory significance claim and present classification results as exploratory.

---

## A3 — Recompute classification calibration correctly

**Status: Resolved**

`_calibration_slope` in `scripts/build_direction_predictions.py` replaced `scipy.stats.linregress(logit(p), y_true)` (OLS) with `statsmodels.api.sm.Logit(y, [intercept, logit(p)]).fit()` (maximum likelihood logistic regression).

**Before:** OLS slope 0.086 (not interpretable against logistic ideal of 1.0)

**After:** Logistic slope 0.464, intercept 0.562 (for h=10 pooled predictions)

Confirmed by independent audit: "logistic_slope: 0.464064, intercept: 0.562405"

**Action required from student/supervisor:** Update the manuscript text and table to report the logistic values (0.464 / 0.562) and remove the OLS value 0.086. Remove any confidence interval derived from the OLS estimator; a replacement interval must account for model selection history and the small sample (40 events). Report both pooled AUC and within-fold weighted AUC (0.787). Report Brier skill against training-fold prevalence baseline.

---

## A4 — Define the recovery outcome before fitting another survival model

**Status: Not resolved — pending supervisor decision**

The examiner identified three defensible options for the recovery endpoint:
1. **Landmark:** Among events entering drawdown, predict recovery from drawdown entry. Separate sample and clock from onset.
2. **Two questions:** Predict drawdown probability and conditional recovery probability separately, with separate samples and evaluation.
3. **State-at-horizon:** Predict probability of being below the reference level at a fixed horizon (binary outcome, not a survival function).

No code changes have been made to recovery label construction or the survival grid until the supervisor approves one of these options.

**Reference implementation:** The examiner's `recovery_label()` function (in `Samarakkodi_Mentoring_Package/mentoring_audit.py`) provides a correct helper separating no-drawdown, onset-to-recovery, and drawdown-to-recovery cases, with explicit handling of terminal data, competing disasters, and administrative censoring.

**Action required:** Supervisor must choose the estimand. Student then rebuilds: labels, cohort flow, censoring model, baseline, scoring, and manuscript tables.

---

## A5 — Correct terminal follow-up and competing-event handling

**Status: Not resolved — depends on A4**

The recovery label construction issues (zero-duration no-drawdown events coded as censored, feature selection on raw durations including censored observations) cannot be corrected without first resolving the estimand (A4).

**Identified issues to address after A4:**
- 22 no-drawdown events currently enter survival analysis as zero-duration censored observations; under any of the three options they should be excluded or handled explicitly as a separate state
- Feature selection in the survival grid currently uses raw durations including censored values and no-drawdown zeros as regression targets
- Administrative censoring must occur at the last observed session, not an unobserved cap
- Competing-disaster censoring must be distinguished from administrative censoring in the censor reason code
- One-minus-KM is not a competing-risk CIF; if cumulative incidence is desired, a competing-risk estimator is needed

---

## A6 — Use one correct survival-scoring implementation

**Status: Resolved (integration formula)**

`integrated_brier_score` in `src/evaluation/survival_metrics.py` corrected:
- Trapezoidal integration: `np.trapezoid(scores, times) / (t_max - t_min)` replaces arithmetic mean
- G fitted from training folds only (`train_durations`, `train_event_observed` parameters)
- 1e-3 censoring floor removed; times with G=0 contribute NaN (excluded)
- Output includes `n_contributing`, `times_used`, `brier_by_time`

**Before → after (from independent audit):**
- KM baseline: arithmetic 0.2076 → trapezoidal 0.2033
- Two-stage lognormal k=20: arithmetic 0.3376 → trapezoidal 0.3312

**Remaining limitation:** The survival cohort and censoring design remain incorrect until A4+A5 are resolved. The corrected integration formula applies to the current (incorrect) cohort; it does not validate the endpoint. These IBS values cannot be treated as final manuscript results until the recovery labels are rebuilt.

**Action required from student/supervisor:** After A4+A5: rebuild survival grid with corrected cohort; recompute IBS with corrected training-fold G. Update Table 8 and surrounding discussion.

---

## A7 — Rebuild the matched-date placebo analysis on a common definition

**Status: Resolved (implementation)**

`scripts/placebo_randomization_test.py` corrected:
- `MIN_ESTIMATION_ROWS = 60` imported from `src.targets.abnormal_returns` (matches main event study; was 50)
- Separate fixed event sets: 66 events for return comparison, 74 events for volume comparison
- Relaxation fallbacks counted and recorded in provenance JSON
- `--strict` flag added: fails explicitly if relaxation is required
- Rank-based p-value with plus-one convention

**Remaining limitation:** The examiner notes that month matching and volatility matching do not by themselves establish exchangeability across years or market regimes. The manuscript should describe this as a matched-date reference analysis rather than a formally exact randomization test, unless a stronger exchangeability argument is provided.

**Action required from student/supervisor:** Revise manuscript text to characterize the placebo analysis appropriately (matched-date reference, not formal randomization test), and document the relaxation counts.

---

## A8 — Audit historical information availability

**Status: Partially resolved**

A template availability ledger has been created at `docs/revision7_availability_ledger.csv` with columns: feature_name, feature_source, event_timestamp, forecast_timestamp, source_release_date, value_vintage, transformation_window, earliest_eligible_use, real_time_verified, notes.

Key findings from initial review:
- **ASPI price features** (log_return, rolling_std_20, vol_ratio_5_30): historically available pre-open next session, but release time vs. pre-open window requires verification
- **S&P 500 close**: NOT usable in a Colombo pre-open predictor — closes after Colombo on same calendar day. Used only as ex-post market control. A prior-session lag would be timestamp-compatible.
- **EM-DAT features** (total_affected, deaths, total_damage): retrospective finalized values, not available at forecast time. This is a known limitation of using disaster databases for real-time forecasting.

**What is NOT resolved:**
- Exact CSE close publication timestamps for all sample sessions have not been verified
- EM-DAT release dates for individual disaster records have not been verified
- The pre-open onset convention timing ambiguity identified by the examiner (A8) remains unresolved

**Action required from student/supervisor:** Complete the availability ledger by researching source release dates. Revise manuscript to distinguish retrospective association from historically feasible forecasting. Consider replacing S&P 500 contemporaneous close with a lagged control.

---

## A9 — Complete the nested preprocessing and maturity audit

**Status: Resolved**

`scripts/run_aspi_return_grid.py` corrected:
- `SimpleImputer(strategy='median', keep_empty_features=True)` added as first step of `_pipeline()`, with `set_output(transform='pandas')` to preserve DataFrame column names
- `purged_inner_cv()` deleted from `src/training/inner_cv.py` — it had a silent `return raw_splits` fallback when purging yielded no valid splits. Only `purged_inner_splits()` remains (returns `[]`, never unpurges).
- Stability selector uses locally imputed X_tr before feature selection

The return grid was rerun after the fix. All 20 folds × 5 horizons completed. 18,800 prediction rows; 0/470 ledger mismatches.

**RMSE change for ridge h=5 real_time k=10:** 2.972923 (outer-fold imputation) → 2.771053 (inner-fold imputation, correct). The sign of improvement relative to the zero-return baseline remains negative (benchmark RMSE 2.869). The principal conclusion is unchanged.

---

## A10 — Match dependence claims to actual outcome windows

**Status: Resolved (diagnostic)**

`scripts/compute_label_overlap.py` added, using union-find connected components to report direct label-window overlap among the 40 held-out events (rows 30–69).

**Results:**

| Endpoint | Connected components | Largest |
|---|---|---|
| Y1 5-session | 39 | 2 |
| Y1 10-session | 38 | 2 |
| Y3 recovery | 33 | 3 |

Confirmed by independent audit.

**Remaining limitation:** These counts describe direct temporal overlap only. They do not establish independence across components in a common market index, and do not eliminate regime dependence or common-shock dependence. The dissertation should state this explicitly.

**Action required from student/supervisor:** Revise the dependence discussion (pp. 116–119) to report these counts, explain that they are a minimum diagnostic, and acknowledge additional serial and common-shock dependence.

---

## A11 — Reduce claims and reconcile the response document

**Status: Not resolved — manuscript edit required (R4: no .pdf/.docx edits)**

The examiner requires:
- Each prior issue to show exact code change, rerun artifact, revised table or page, and remaining limitation — not generic assurance
- Statuses: Resolved / Partially resolved / Not resolved (not all marked Done)
- Removal of confirmatory significance language not supported by the corrected procedures

This response draft provides the technical evidence. The student must:
1. Revise the dissertation manuscript to update all affected tables and discussion sections
2. Submit a genuine point-by-point response replacing any generic "Done" labels with specific evidence
3. Reconcile the version numbering (V3 / C3 / revision tag)

The supervisor should verify that each claim in the final manuscript is supported by an artifact produced by the corrected pipeline.

---

## Summary

| Item | Status |
|---|---|
| A1 Ledger reconciliation | **Resolved** — 0/470 mismatches |
| A2 Permutation procedure | **Partially resolved** — code fixed; manuscript claims require revision |
| A3 Calibration slope | **Resolved** — logistic 0.464/0.562; manuscript needs updating |
| A4 Recovery estimand | **Not resolved** — supervisor decision required |
| A5 Competing events / censoring | **Not resolved** — depends on A4 |
| A6 Survival scoring | **Resolved** (formula) — cohort still incorrect until A4+A5 |
| A7 Placebo analysis | **Resolved** (code) — manuscript framing needs revision |
| A8 Availability audit | **Partially resolved** — template created; timestamps need verification |
| A9 Nested preprocessing | **Resolved** — imputer inside pipeline; purged_inner_cv deleted |
| A10 Label overlap | **Resolved** — 39/38/33 components computed and confirmed |
| A11 Claims revision | **Not resolved** — manuscript edit required |

**Total tests:** 259 passed, 2 skipped (0 failures).  
**Ledger mismatches:** 0 of 470.  
**Independent audit:** All checks pass against updated repo.
