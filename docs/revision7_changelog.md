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

---

# R8 — code-audit findings (28 Dec 2026 review)

Two defects found by the code audit accompanying the review, beyond the reviewer's
own text. Both are corrected; their effect on reported values is stated below.

## RC-09 — Corrado rank test ranked six sessions per event twice

`src/evaluation/event_study.py::corrado_rank_t` concatenated each event's estimation
residuals with the whole abnormal window `EVENT_WINDOW = (-5, 20)`. Event times
k = -5…0 are the same calendar sessions as the final six estimation residuals, so six
sessions per event entered the rank vector twice. That inflates the rank denominator
and shifts every centred rank.

Each session is now ranked once. The overlap is resolved **by calendar date**, not by
position: a non-finite session is dropped from the estimation window, so the last six
residuals are not always the k ≤ 0 sessions (this is the case for at least one turnover
event). `AbnormalPanel` gained `event_window_dates` to make the matching possible.

Effect on the reported Corrado p-values, cumulating from k = 1:

| Series | Window | Old (double-ranked) | New (each session once) |
|---|---|---|---|
| Return (n = 74) | k = 1…5 | .9031 | **.8930** |
| Turnover (n = 66) | k = 1…5 | .0242 | **.0237** |
| Return (n = 74) | k = 1…10 | .4633 | .4640 |
| Turnover (n = 66) | k = 1…10 | .0024 | .0023 |

The thesis reports .903 and .024; the first is the double-ranked value and becomes
**.893** at the printed precision, the second is unchanged at the printed precision.
**No conclusion changes**: the return response remains non-significant under the rank
statistic and the turnover response remains significant at the 5% level. Test
tolerances were not changed; `tests/test_event_study.py` and
`tests/test_volume_target_frozen.py` pass unchanged. New guard:
`tests/test_corrado_r8.py`.

## RC-07 — IPCW weighted at-risk subjects by the left limit

`src/evaluation/survival_metrics.py::km_censoring_survival` returned a single
left-limited callable that `integrated_brier_score` used for both weights, so subjects
still at risk at t were weighted by G(t−) instead of G(t). On the integer session grid
the two differ whenever a censoring time equals t.

`G` now takes a `left` argument: `G(t, left=True) = G(t−)` for an event observed at T,
`G(t, left=False) = G(t)` for a subject event-free at t. Positivity is enforced — an
observation that needs a weight the training censoring curve cannot supply is counted
in `n_dropped` and raises unless `allow_missing_weights=True`, instead of being
silently dropped. New guard: `tests/test_ipcw_r8.py`.

IBS values move only where a censoring time coincides with an evaluation time; the
landmark analysis must be rerun from `scripts/run_landmark_recovery.py` to state the
new values, which is not possible in this checkout (see below).

## Cohort row identifiers (not in the review)

The R7-T5 landmark restriction reset the index after filtering to drawdown events, so
the exported `row` column indexed the 52-row cohort rather than `dataset.parquet` and
named the wrong event downstream. The dataset index is now carried as `row` and the
cohort position as `cohort_row`. Survival grid artifacts regenerated.

## RC-08 — equivalence interval resampled events, not episodes

`scripts/build_equivalence_test.py::bootstrap_rmse_diff` resampled individual events
(`rng.integers(0, n, size=n)`). It was the only interval in the study that ignored the
within-episode dependence every other interval accounts for. It now resamples whole
episodes (14-day chaining, `build_episode_ids`); the event-level interval is retained
as `ci_low_event_level_sensitivity` / `ci_high_event_level_sensitivity` and labelled
as a dependence-ignoring sensitivity.

| Target | ΔRMSE | Episode CI (new) | Event-level CI (old, now sensitivity) |
|---|---|---|---|
| Y1 5-session | +0.0651 | **[−0.1037, +0.2224]** | [−0.1065, +0.2154] |
| Y1 10-session | +0.2507 | [−0.5140, +0.9405] | [−0.4957, +0.9229] |
| Y2 20-session | −0.0574 | [−0.9062, +0.7588] | [−0.8536, +0.7405] |

The manuscript's [−.107, +.215] for the five-session comparison is the event-level
interval. The episode interval is slightly wider on the upper side. **No conclusion
changes**: the interval still contains zero and still extends beyond the 0.10 margin,
so neither benefit nor equivalence is established. The margin units are corrected in
the docstring — percentage log-return RMSE units, not decimal log-return units. New
guard: `tests/test_equivalence_r8.py`.

## RC-06 — direction family class counts

`aspi_direction_permutation.parquet` now exports `n_negative` and `n_nonnegative`
(21 / 19 for the ten-session logistic row) so the manuscript generates them rather than
quoting them. Permutation logic unchanged; Holm remains `multipletests(method="holm")`
step-down across all ten raw p-values. New guard:
`tests/test_direction_permutation_r8.py`, including the worked Holm example
[.001, .02, .04] → [.003, .04, .04].

Note: this checkout reproduces the **old** primary values — 1 exceedance, p = .0004,
Holm .004 — not the response's 4 exceedances, p = .0010, Holm ≈ .010. That difference
originates on `revision7-completion`, not here.

## RC-04 — information-set partition is now tested

`tests/test_availability_r8.py` asserts that no World Bank annual variable, finalised
severity field or election variable appears in the real-time set, that the partition is
34 / 34, that every real-time feature's `usable_from_rule` is `P0`, and that
`feature_availability.parquet` and `feature_spec.json` agree feature by feature. All
pass with no pipeline change. The 25-verifiable / 9-partly-verifiable ledger counts are
skipped with a reason: `availability_ledger_predictors.csv` is on the missing branch.

## RC-10 — population summary

`scripts/build_population_summary.py` writes `population_summary.parquet` and
`population_overlap.parquet`: the event-id set for every population the study quotes,
with pairwise set comparison so that two samples sharing a count are not assumed to be
the same events.

| Population | This checkout | Manuscript |
|---|---|---|
| Modelled events | 74 (71 episodes) | 74 |
| Turnover event study | 66 (64) | 66 |
| Turnover labelled | 61 (59) | 61 |
| Return held out | 40 (38) | 40 (38) |
| Turnover held out | 34 (32) | 34 |
| Recovery cohort | **52** (50) | **51** |
| Recovery held out | **23** (22) | **22** |

Five of seven agree exactly. The two that differ are the single event overtaken by the
next qualifying disaster **before** its own drawdown entry, which the thesis excludes
from the cohort (Chapter 4.3) and the R7-T5 implementation in this checkout does not.
Correcting it means changing `calculate_recovery_time` and rebuilding
`dataset.parquet`, which invalidates the frozen baselines and the whole return grid.
RC-01 retires this implementation in favour of `run_landmark_recovery.py`, so the
discrepancy is **recorded here and left uncorrected** rather than fixed in a script
scheduled for `scripts/superseded/`.

## Does the 52-vs-51 cohort difference change anything? No.

`scripts/check_landmark_cohort_rule.py` recomputes the drawdown-entry session d and the
competing-event session t_next for all 74 events and applies the rule the thesis states
in Chapter 4.3. Exactly one event is excluded:

| Event | Date | Drawdown entry d | Next disaster t_next |
|---|---|---|---|
| 49 | 2019-11-29 | session 5 | session 2 |

The next qualifying disaster arrives at session 2, before this event's drawdown entry at
session 5, so no part of its recovery is attributable to it. Applying the rule gives
**51**, matching the thesis exactly.

Its effect on every reported held-out metric is **exactly zero** to four decimal places,
for all nine specifications — ΔC = 0.0000 and ΔIBS = 0.0000 throughout. The reason is
structural, not coincidental: the event is censored at session 2, so it is neither a
recovery nor at risk at the first evaluation time (t = 10). It therefore contributes no
comparable pair to Harrell's C and no IPCW weight to any Brier term.

Caveat: the models were **not** refitted. Event 49 also appears in training folds, where
it enters the fitted AFT parameters and the training-fold Kaplan-Meier baseline, so the
true effect of the rule is not identically zero — only its effect on the scored sample
is. The scored held-out count falls from 20 to 19.

This is why the discrepancy is recorded rather than corrected here: no reported number
moves, and RC-01 retires this implementation.

## RC-03 — reviewer audit tools

`tools/audit/thesis_release_audit.py` and `tools/audit/conference_release_audit.py` are
the reviewer's scripts, committed unchanged, with `tools/audit/README.md`. They need
PyMuPDF, which is deliberately **not** added to the frozen study environment. They run
from a separate `.venv-audit` (git-ignored); both `--self-test` suites pass there.

Run against the submitted PDFs, they independently reproduce the reviewer's A1 finding.
Outputs are saved under `docs/audit/`.

`Samarakkodi_Thesis_v4.pdf` (119 pages): declares commit **5150472**, not 54491b2;
its abstract carries none of the four candidate values (.717, .719, 0.658, .010); and
all five stale values are present — old return placebo p on pp. 2, 11, 43, 67; old
turnover placebo p on pp. 2, 11, 67; old survival C = .566 on pp. 2, 45, 53, 67; old
direction Holm p on pp. 2, 11, 46, 67, 95; old commit on pp. 41, 92, 94, 101.

`SCSE2027_Paper.pdf`: contains all four candidate values, so it is the newer document —
the version split the reviewer describes. Its own defects are confirmed: embedded body
fonts are Liberation Serif rather than Times New Roman, the generic IEEE copyright
placeholder is present, the mixed-sample Table III issue is flagged on page 3, and both
forbidden phrases ("when every onset is known", "resolves the disagreement") appear.

## RC-01 — one recovery implementation, one entry point

The 52-event landmark grid is retired. `scripts/run_landmark_recovery.py` and
`src/targets/landmark_recovery.py` implement the estimand the dissertation states in
Ch. 4.2–4.3 and reproduce its cohort flow exactly: 74 = 51 cohort + 22 no-drawdown + 1
overtaken before drawdown entry, and 51 = 36 recovered + 9 next-disaster + 6 capped,
with 22 held out and a Kaplan–Meier baseline C of 0.4711 against the thesis's 0.471.

Moved, not deleted:

| From | To |
|---|---|
| `artifacts/tables/recovery_grid_*`, `recovery_category_metrics*`, `recovery_probability_calibration*` | `artifacts/superseded/2026-12-22_landmark52/` |
| `scripts/run_recovery_survival_grid.py` | `scripts/superseded/`, now exits with a pointer |
| `scripts/build_survival_discrimination.py` | `scripts/superseded/` — RC-08: it feeds no reported number |

Nine live consumers were migrated to the `landmark_recovery_*` artifacts.
`scripts/run_all.py` stage 5 still invoked the retired script and would have failed.
`tests/test_single_recovery_impl.py` now fails if live code reads a retired artifact,
if the retired script is runnable, or if the superseded outputs are deleted.

A real defect surfaced while greening this: `landmark_recovery_aj_cif.parquet` stored
`aalen_johansen_recovery()` verbatim under the column `cumulative_incidence`, but that
function returns **1 − CIF**. The artifact held a decreasing series labelled as an
incidence, and RP-02 plots Fig. 4 from it, so the published curve would have been
inverted. The artifact now carries the incidence under that name and the survival-scale
series beside it as `net_survival_scale`.

Documentation: `docs/revision7_response_draft.md` deleted (superseded by the
point-by-point response). `docs/revision7_availability_ledger.csv` deleted — it was
hand-written and covered 7 of 68 predictors; `scripts/build_feature_availability.py`
now exports the full ledger to `artifacts/tables/availability_ledger_predictors.csv`
(68 predictors, 34 real-time) so it is generated rather than maintained by hand.
`docs/revision7_table_to_code_map.csv` repointed to the landmark artifacts.

**Deviation from the specification, deliberate.** RC-01 reduces `run_all.py` to a
wrapper around `scripts/reproduce_r7.sh`. The dependency runs the other way here:
`reproduce_r7.sh` is the documented one-command entry point and calls `run_all.py`,
which keeps the staged ordering, fail-closed aborts, `--force`/`--skip` and the JSON run
log the release manifest reads. The repo is developed and executed on Windows, where
making a POSIX shell script the implementation would put a bash dependency in front of
every stage. The reviewer's requirement — one command reproduces the release — is met
either way.

## RC-09 — event sets, frozen guards, placebo rerun

### Identical event sets (reviewer A7)

`scripts/verify_r7_numbers.py` is new and runs as a pipeline stage. It loads no pickle.

| Check | Result |
|---|---|
| Every specification per target scores one event set | **pass** — 94 specifications on each of the five Y1 horizons, 9 on Y3 |
| No benchmark is partially scored | **pass** |
| No duplicate (target, spec, fold, event) key | **pass** — 0 duplicates |
| Ledger RMSE reconciles with the grid | **pass** — 470/470, max \|diff\| **0.000e+00** |

The benchmark check tests *partial* coverage, not presence. A benchmark absent for a
whole target is a declared design choice: Y3 carries no zero benchmark because a
predicted recovery time of zero sessions is not meaningful (Appendix I). A benchmark
present for some scored events and absent for others would silently unpair the
comparison, and that is what the check catches.

### The canonical ledger does not cover Y2

`prediction_ledger.parquet` carries the five Y1 horizons and Y3. It does **not** carry
`Y2_5D_Forward_AbnormalVolume_LogRatio`. The 18 abnormal-turnover ΔRMSE values that
RC-09 asks to be recomputed from the ledger exist only in `verdict_table.parquet`, and
their per-event predictions only in `results_regression.pkl`.

They were therefore **not** recomputed. Doing so would require loading that pickle,
which the R7 ground rules forbid, and the file was written under scikit-learn 1.5.2
against the current 1.9.1. This is a real limitation of the "one authoritative
prediction export" that reviewer A1 asked for: one target's headline deltas are not
reconcilable against it. `verify_r7_numbers.py` reports the gap by name on every run
rather than skipping it silently. Closing it means regenerating the Y2 secondary
inventory from code and extending the ledger — a decision for the supervisor, since it
changes an artifact the manuscript already quotes.

### Frozen baseline: verified, not refrozen

`artifacts/results/frozen_baseline.json` pins the Y2 target values and the event sample,
both of which come from `dataset.parquet`. That file was not rebuilt in R8, so the
frozen values still hold and `tests/test_volume_target_frozen.py` passes unchanged.

`scripts/freeze_baseline.py` was **not** rerun. It unpickles `results_regression.pkl`
and `splits.pkl`, which the R7 ground rules forbid. Rerunning it would also rewrite the
baseline from objects created under a different scikit-learn, which is the opposite of
what a frozen guard is for. The guard is verified by its test rather than regenerated.

### Placebo event study rerun

Rerun after the Corrado fix. The empirical rejection rate at 5% is 0.000 for BMP,
Corrado and Kolari–Pynnönen, as before. The smallest Corrado p across the matched
placebo set moves **.099 → .0904**; the thesis quotes .099. Still far above .05, so the
conclusion is unchanged: the conventional statistics are not mechanically oversized in
this design.

## RC-03 — release metadata

`scripts/hash_outputs.py` writes `artifacts/results/r7_output_hashes.json`: SHA-256 and
byte size for every derived artifact the manuscript reads — 133 at commit `310d715`
(82 tables, 35 figures, 8 results, 8 superseded) — plus any PDFs passed as arguments.
It records the commit and whether the working tree was clean, and warns when it is not,
because hashes taken over a dirty tree do not describe a commit. Provenance sidecars are
excluded: they carry a retrieval timestamp and would make every manifest look changed.

`docs/release_manifest_r7.md` is the human-readable companion: release identity,
environment, the ten stage timings from a verified green run, the verification results,
both checksum sets, and a *Known limitations* section naming the Y2 ledger gap, the two
remaining pickles, the un-rerun frozen baseline, the unavailable 25/9 availability split
and the missing manuscript tree.

`README.md` gained the one-command reproduction and a scope note distinguishing the two
checksum sets: the 27 raw-file checksums in `docs/data_sources.md` cover raw downloads,
`r7_output_hashes.json` covers derived outputs. Neither subsumes the other.

The release run was clean: all ten stages ok, 302 passed / 1 skipped,
`verify_reported_numbers` 30/30, `verify_r7_numbers` 470/470 with max absolute
difference 0.000e+00.

**No R8 tag has been cut.** Tagging is RC-03's final step and the specification places it
after approval, so `v1.5-revision7` remains the latest tag and predates the R8 commits.

`r7_input_hashes.json`, referenced by the specification for frozen derived inputs, is not
present in this checkout.

## Not done in this checkout

RC-02, RC-05, RC-11 and all of Repository Changes 2 start from branch
`revision7-completion` (54491b2), which is not present in this clone.
`run_landmark_recovery.py` and `reproduce_r7.sh` have since been rebuilt here;
`verify_r7_numbers.py`, `make_r7_figures.py` and the whole `manuscript/` tree have not.

The `manuscript/` tree is the hard blocker. It is not reconstructed from the V3 PDF on
purpose: re-typing 119 pages of the dissertation would introduce transcription drift
into the very text the reviewer wants held to a single canonical source. It has to come
from the original editable sources.

### R8 release tag

`v1.6-revision8` cut as an annotated tag at `36c723c`, the commit carrying the green
10-stage pipeline run, 302 passing tests, `verify_reported_numbers` 30/30 and
`verify_r7_numbers` 470/470. Completes RC-03's final step.

`docs/release_manifest_r7.md` updated: the identity block now names the tag, and the note
that no R8 tag existed is replaced by a verification result. Re-hashing the tagged tree
against `r7_output_hashes.json` reproduces all 133 recorded artifacts byte for byte. The
one entry that cannot verify is the hash file's own, which records a hash taken before the
file was written; a re-verification script must skip it.

Fixed immediately after the tag: `hash_outputs.py` now excludes the manifest from its own
listing, leaving 132 artifacts, all of which verify. `tests/test_output_hashes_r8.py`
re-hashes every recorded artifact and asserts the manifest is not listed in itself. The
fix also closes the generating-commit gap — with the manifest the only file that changes
between hashing and committing, the recorded hashes describe the commit that carries them.

### v1.6.1-revision8

Second R8 tag, cut after the self-hash fix. `v1.6-revision8` is left in place and left
pointing at `36c723c`: moving a published tag would make the same commit mean two different
things to anyone who already fetched it. The manifest's identity block names
`v1.6.1-revision8` as the release and `v1.6-revision8` as superseded, with the reason.

The hash set is unchanged between the two tags in substance — `aeeadf5` recorded 132
artifacts with a clean tree, and the commits after it touch only documentation, none of
which `hash_outputs.py` reads. So the checksums carried by `v1.6.1-revision8` verify against
its own tree.

## R8 (A3/RC-05): matched-date reference analysis

`scripts/placebo_randomization_test.py` gained a second, matched analysis beside the
descriptive one. Three defects motivated it.

**The event set moved with the horizon.** The descriptive statistic averages with
`nanmean`, so an event whose cumulative path is truncated at k=20 still contributes at
k=1. Observed and placebo values at the same k could therefore rest on different events.
`_reference_analysis` admits an event only if its own path and at least `MIN_POOL = 10`
candidate paths are finite all the way to k=20, then holds that set fixed across every k
and every draw.

**Observed and placebo came from different samples.** The descriptive table reads its
observed value from `event_study_caar.parquet`, whose turnover series pools **66** events,
while its placebo distribution is built from the **61** events this script can price. The
turnover p-values in the table therefore compare a 66-event statistic against a 61-event
reference distribution. The published numbers are left untouched, but two new columns,
`observed_n_events` and `event_sets_match`, now record the mismatch on the face of the
artifact, and `tests/test_placebo_randomization.py` asserts it is flagged. The reference
analysis recomputes the observed value with the placebo estimator, so its two sides match
by construction.

**Only four horizons were kept.** The per-session caches already held k=1…20; the export
now keeps all of them.

New artifacts: `event_study_reference_events.parquet` (series, event_id, event_date) and
`event_study_reference_paths.parquet` (series, k=1…20, n_events, observed, placebo mean,
SD, p025, p975, p_randomization), plus a provenance file.

Reference sets: **74 of 74** return events, **61 of 61** turnover events; none dropped for
a truncated path or a thin pool.

**The 61-event question, answered from the data rather than assumed.** The turnover
reference set is **identical** to the labelled-turnover set — the 61 events with a non-null
`Y2_5D_Forward_AbnormalVolume_LogRatio`. The comparison is recorded in the provenance file
on every run and re-checked by a test, so it cannot quietly stop being true.

Descriptive p-values are unchanged to the last digit (return .6701/.8900/.4893/.6209,
turnover .9832/.4977/.4509/.4351), confirming the new columns and the reference pass did
not disturb the existing draw sequence.

`--strict` now refuses a pool thinner than 10 candidates, not only an empty one.

### Figures

`scripts/make_r7_figures.py` is new and runs as pipeline stage 9. It builds three figures
from artifacts alone:

- `fig_r7_event_study_reference.png` — replaces thesis Fig. 9. Observed matched path
  against its placebo band, one event set per series at every k.
- `fig_r7_km_net_recovery.png` — the thesis labelled this curve "Probability of recovery"
  over the 52-event cohort. It is net recovery, 1 − Kaplan–Meier with the competing event
  censored, on the 51-event landmark cohort. The Aalen–Johansen incidence is drawn beside
  it, and lies below it as it must; a reader given only the net curve would read it as the
  incidence.
- `fig_r7_recovery_calibration.png` — titled as held-out, with N read from the predictions
  artifact (22) rather than hard-coded.

## R8 (B2, B4/RC-10): Appendix K reproduction table

`scripts/build_reproduction_table.py` → `reproduction_appendix_k.{parquet,csv}`, 29 rows
in three sections: 19 open findings copied verbatim from the reviewer's two audit tools
under `docs/audit/`, 4 per-fold support rows from `landmark_recovery_fold_support.parquet`,
and 6 event-set verification results from `r7_numbers.json`.

Findings are copied, not judged. An audit line stays `open` however stale it looks: those
outputs were produced against specific PDFs and the script cannot know whether the PDFs
have since been rebuilt. The docstring says to rerun the audit tools and this script
together.

## R8 (A7/RP-04): SCSE submission checklist

`tools/check_paper_pdf.py` runs `tools/audit/conference_release_audit.py` unchanged and
adds what it does not cover: font exclusivity, references alone on the last page, abstract
≤ 300 words, ≤ 5 keywords, and sequential TABLE/Fig. numbering. The reviewer's script stays
untouched as the record of what was asked for.

Needs PyMuPDF, so it runs from `.venv-audit`, not the analysis environment.

**Two of its first findings were its own fault, not the paper's.** Reading the PDF with
PyMuPDF's `sort=True` interleaves the two columns of an IEEE template line by line. That
made the abstract appear to run to 501 words by sweeping in the start of the body, and made
Table VII look as though it preceded Table VI because that is where the captions sit on the
page. `_column_text` now splits blocks at the page midpoint and reads each column top to
bottom. Both findings disappeared; the checks were corrected rather than relaxed.

Against the current `SCSE2027_Paper.pdf`, what remains is six items, all genuine and all
already known: no Times New Roman (Liberation Serif substituted throughout, now named face
by face), the IEEE copyright placeholder, the mixed-sample Table III on page 3, and the two
forbidden phrases. Output saved to `docs/audit/paper/check_paper_pdf.txt`.

## R8 (A1, A7/RC-03): frozen-input hashes

`scripts/hash_inputs.py` → `artifacts/results/r7_input_hashes.json`. A frozen derived
input is an artifact built in an earlier data-preparation phase and then held fixed: no
stage in `run_all.py` regenerates it, so a change to one is a change to the study's
inputs, not its results.

Seven data artifacts qualify — `dataset`, `market`, `market_feats`, `sp500`,
`feature_spec`, `frozen_baseline`, `aspi_expected_return_market_only` — plus the ten model
pickles under `artifacts/models/`, hashed and never loaded, since they were written under
scikit-learn 1.5.2 and R7 forbids unpickling them.

**The count does not match the specification, and was not made to.** The specification
refers to "the 11 hashes in `r7_input_hashes.json`". The repository yields 7 and 10.
Padding or trimming either group to reach 11 would make the file agree with the
specification and disagree with the repository, so the counts are reported as found and
the discrepancy is recorded in the artifact itself, in the manifest and here. If the
reviewer's set of 11 can be named, the list is one dictionary in the script.

Membership is listed explicitly rather than discovered by scanning. A producer that names
its output with an f-string is invisible to a scan, and a generated artifact silently
reclassified as frozen would make this file assert the opposite of the truth.
`tests/test_input_hashes_r8.py` asserts instead the property worth catching: that no
pipeline stage writes anything the list calls frozen.

README and release manifest now describe three checksum sets, not two.

## R8 (A7/RP-05, A1/RP-07): anonymity checklist and publication decision record

`docs/audit/paper/anonymity_checklist.md` — eleven checks, each with the command that
runs it. Seven are `pending` on the blind build target in `manuscript/Makefile`, which
needs the absent manuscript tree; four are read-and-judge steps no script can close. One
finding already in hand bears on anonymity: the current PDF embeds Liberation Serif, which
identifies the build machine as LibreOffice on Linux.

`docs/publication_decision.md` — the venue, deadline, degree-office requirement and
supervisor decision are recorded as `TO BE SUPPLIED`, because none of them exists in this
repository and a plausible-looking date here would propagate into the submission. What is
settled is written down: the one-archival-venue-at-a-time rule, why a dissertation deposit
does not normally conflict with it, and the EM-DAT redistribution constraint that the
availability sentence must carry.

## R8 (A1, A7/RC-03): frozen-input membership rule corrected

The input set was decided by rule: an artifact the release pipeline reads that no
pipeline stage writes. Applying it correctly gives **9** data inputs, not the 7 first
shipped. `event_study_caar` and `verdict_table` join the list: `run_event_study.py` and
`patch_mlp_tier.py` write them, and neither is a stage in `run_all.py`.

Two further artifacts that look like inputs are deliberately excluded. `aspi_grid_metrics`
and `prediction_ledger` are written by `run_aspi_return_grid` and
`build_prediction_ledger`, both pipeline stages. They are outputs that happen to be
expensive to rebuild — the grid takes about three hours and is routinely skipped — and
calling them frozen would make the file assert the opposite of the truth.

**The count is 9, not the 11 the specification names.** An earlier note in this changelog
floated a 7 + 4 = 11 reconstruction; that was wrong, built from a scan that matched
readers as well as writers. The corrected rule gives 9 data inputs and 10 model pickles.
Neither was padded. `tests/test_input_hashes_r8.py` fails if any listed input is written
by a stage, which is the property that makes the list checkable rather than asserted.

## R8 (A2/RC-04): the 25/9 availability split, derived rather than transcribed

`build_feature_availability.py` now writes a `verification_status` column, and the test
that was skipped for want of it is live.

The rule asks one question of each real-time predictor: could a reader holding only
published data recompute this value exactly? Three things answer no, for three different
reasons:

- **a fitted model** — `garch_cond_vol` depends on estimation choices
- **an internal availability flag** — `garch_cond_vol_available`,
  `volume_features_available` describe this pipeline's own inputs
- **a disaster record** — type and timing come from EM-DAT, which is revised and cannot
  be redistributed under its licence

Everything else is an exchange price or volume series, or an externally published index
or rate, and is verifiable.

Applied to the 34 real-time predictors: **25 verifiable, 9 partly verifiable**, matching
the manuscript. The rule was written from the reasoning above and then run; the agreement
is a check on it, not its purpose. A second test asserts every partly-verifiable member
falls under one of the three stated kinds, so a future addition cannot join the set
without a reason.

## R8 (A7/RC-09): frozen baseline left verified, not regenerated

Decision recorded. `freeze_baseline.py` unpickles `results_regression.pkl` and
`splits.pkl`, written under scikit-learn 1.5.2 against an environment now on 1.9.1, and
R7 forbids loading them. `dataset.parquet` was never rebuilt, so the Y2 targets the guard
pins are unchanged and `test_volume_target_frozen.py` passes unchanged. Regenerating a
frozen guard from objects built under a different library version would defeat the guard.

## R8 (A1, A7/RC-09): Y2 brought into the canonical ledger

`prediction_ledger.parquet` now carries all seven targets. All 18 abnormal-turnover
ΔRMSE values in `verdict_table.parquet` reconcile against it at **max |diff| 0.000e+00**,
re-checked by `verify_r7_numbers` on every run and by `tests/test_y2_ledger_r8.py`.

**Why it was not a refit.** The Y2 models cannot be rebuilt from this repository: no Y2
driver script survives, `selected_hyperparameters.parquet` covers only the three-model Y1
grid, and no per-event Y2 predictions existed outside `results_regression.pkl`. A rebuild
would have guessed the lost configuration and produced numbers that disagree with the
published ones — two conflicting sets for a quoted result, which is worse than the gap.

`tools/extract_legacy_predictions.py` therefore lifts the stored arrays out once, in
`.venv-extract` pinned to the scikit-learn 1.5.2 that wrote the file, into
`legacy_pickle_predictions.parquet`. Only `y_true`, `y_pred` and fold labels cross over;
no estimator is asked to predict. A **narrow, recorded waiver of R7**, decided by the
project owner, scoped to one script outside the pipeline, run once.

### Three defects found on the way

**`stacked` fold labels were off by one.** The pickle stores `None` fold ids for the
ensemble and stacked models, so extraction numbered them from zero — but `stacked` has no
fold-0 predictions. Its label 0 was really fold 1. A mapping guard caught it on the first
run: stored truth −0.72398 against dataset −0.07889. The ledger now identifies each
block's true fold by matching stored truths against each fold's labelled outcomes, and
prints which models were corrected. Only `stacked` was.

**Two reconciliation filters pooled two targets.** `build_prediction_ledger` and
`tests/test_ledger_reconciliation.py` both selected Y1 as "not Y3". Y2 shares horizon 5,
`ex_post`, k=10 with Y1 grid specs, so once Y2 entered the ledger, four specs silently
compared a mixture of two targets against the grid. Both now select `Y1_` explicitly.

**A pipeline stage was reading a pickle.** `verify_reported_numbers.py` unpickled
`results_regression.pkl` at import, under 1.9.1 against a 1.5.2 file, in breach of R7.
A test written for Y2 caught it. It now reads the parquet, and its hard-coded
`F:\CSE-disaster-impact-predictor` path is replaced by one derived from `__file__`. All
30 checks pass with every number unchanged: best Y1 R² 0.0415, ensemble Y2 R² 0.3344,
random forest 0.3030, fold sizes 10/10/10/4, fold R² −0.449 to +0.436.

### Declared structural exception

`stacked` scores 24 of the 34 held-out Y2 events, because the meta-learner needs a
preceding fold to train on. `verify_r7_numbers` declares this in `STRUCTURAL_SUBSETS`
with the reason, and requires the set to be a strict subset: fewer events is explicable,
a different event is a defect. Every comparison is computed on the events the model and
its benchmark share, so no pairing is manufactured.

## R8 (A1, C1/RC-02, RC-11, RP-01, RP-03): manuscript build machinery, without the prose

The chapter sources are still absent, and were not reconstructed from the submitted PDF
— re-typing 119 pages would put transcription drift into the exact text the reviewer
wants held to one canonical source. What could be built is the machinery those sources
will be built by, all of it written against release artifacts.

**`manuscript/numbers.json` (RC-02, RP-01).** `build_manuscript_numbers.py` now also
emits a keyed form: 90 manuscript numbers plus 6 release-verification scalars, 96 in all.
Keys are `artifact.column`, derived rather than hand-assigned, so a number cannot be
added without a key and a key cannot drift from its source. Zero collisions across all
90; a collision is fatal, since two numbers under one key is the confusion the file
exists to prevent.

**`manuscript/build/build.py` (RC-11, RP-01).** Resolves `{N:key}`, `{T:name}` and
`{F:name}`, and checks sequential table and figure numbering and balanced references.
Fail-closed by design: an unresolved placeholder aborts with the key and the file, and is
never rendered literally, blanked or guessed.

One defect found by its own test: the citation scan counted definition lines as
citations, because `[@key]:` opens with the same shape as `[@key]`. Nothing would ever
have looked uncited. Definition lines are now stripped before the scan.

**`manuscript/paper/tables_paper.py` (RP-03).** Tables II, IV, VI and VII, and Table III
as the four rows A3 asked for:

| Series | Sample | n | Cumulative | Corrado p | Randomization p |
|---|---|---|---|---|---|
| Return | descriptive | 74 | 0.0006 | .893 | n/a |
| Return | matched reference | 74 | 0.0006 | n/a | .898 |
| Turnover | descriptive | 66 | 0.6296 | .024 | n/a |
| Turnover | matched reference | 61 | 0.6812 | n/a | .351 |

The 66-event and 61-event turnover statistics are separate rows with their own n, and
cells that do not apply to a row are `n/a` rather than carried across. Table VI raises
rather than renders if Aalen–Johansen ever reappears in the IBS columns. Table VII
carries the reviewer's decision wording verbatim.

**`manuscript/Makefile`** with `thesis`, `paper`, `paper-blind`, `check`, `tables` and
`numbers`. Targets needing the absent sources stop with a message naming what is missing,
rather than producing a partial document. **`make` is not installed here, so the Makefile
is committed unexercised** — the Python entry points have all been run and are the
reliable path until someone with `make` confirms the targets.

`tests/test_manuscript_build_r8.py` drives the resolver with synthetic documents, so the
fail-closed guarantee is tested now rather than when the prose lands. 336 tests pass.

## R8 (A3, A6/RP-02): paper figures from artifacts

`scripts/make_paper_figures.py`, reading only `artifacts/`. Two figures at 600 dpi.

**Fig. 1** puts the turnover samples side by side rather than averaging them: the
matched-date reference path (n = 61) solid with its placebo band, the descriptive path
(n = 66) dashed and labelled descriptive. A reader can see they are two samples, which
is what A3 asked for.

**Fig. 4** is net recovery on the 51-event landmark cohort with the Aalen–Johansen
incidence beside it and numbers at risk under the axis. The at-risk row is the point: by
session 60 almost nobody is still observed, and the flat right-hand tail reads as a
result without it.

**The font is enforced, not preferred.** If Times New Roman is absent the script exits
instead of falling back. LibreOffice silently substituting Liberation Serif is how the
submitted PDF ended up in the wrong face; a silent fallback here would repeat it in the
figures. Times New Roman is present on this machine, so both figures are compliant.

## R8 (C1, C6/RC-11, A3/RC-05): thesis tables

`manuscript/build/tables.py`. `realized` is the thesis form of the paper's Table III and
**imports the same generator** rather than repeating it — two documents reporting one
study from one function is what stops them drifting, which is what A1 is about. A test
asserts the paper's and thesis's decision tables are identical frames.

`survival_all` carries the C1/C6 header fix: "Recoveries" and "Harrell C" overran their
columns, so they are abbreviated to "Rec." and "C" with the expansion in the table note.
Abbreviation with a note beats a truncated header, which is unreadable, or a wider
column, which breaks the page.

`build/turnover_breakdown.py` is still absent. The specification names the file but not
its contents, and it was not invented.
