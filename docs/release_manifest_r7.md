# Release manifest — R7/R8

What was executed, on what, producing which artifacts. The machine-readable companion is
`artifacts/results/r7_output_hashes.json`; this file is the human-readable summary of the
same release.

Regenerate both with:

```bash
bash scripts/reproduce_r7.sh
python -m scripts.hash_outputs            # add PDF paths to hash the final documents
```

## Release identity

| Field | Value |
|---|---|
| Branch | `main` |
| Commit at pipeline run | `310d715` |
| Commit the hashes describe | `aeeadf5` |
| Release tag | `v1.6.1-revision8` (annotated) |
| Superseded tag | `v1.6-revision8` (at `36c723c`, self-hashing manifest) |
| Previous release | `v1.5-revision7` |
| Reproduction command | `bash scripts/reproduce_r7.sh` |
| Orchestrator | `scripts/run_all.py` (11 stages, fail-closed) |
| Stage log | `artifacts/logs/run_all_20261231_085001.txt`, `run_all_latest.json` |

`v1.6.1-revision8` is the R8 release tag. It supersedes `v1.6-revision8`, which was cut at
`36c723c` after the green pipeline run and then found to carry a hash manifest that listed
itself. Both tags stand; neither was moved. `v1.5-revision7` predates every R8 commit.

At `v1.6-revision8`, `r7_output_hashes.json` recorded 133 artifacts generated at `310d715`,
one of them the manifest itself — an entry that could never verify, since its hash was taken
before the file was written. `hash_outputs.py` now excludes the manifest from its own
listing, as it already excluded the provenance sidecars, leaving 132 artifacts. Every one
re-hashes against the tree, which `tests/test_output_hashes_r8.py` asserts on each run.

The exclusion also removes the generating-commit gap. The manifest is now the only file
that changes between hashing a tree and committing the result, so the recorded hashes stay
valid across that commit instead of naming the commit before it.

## Environment

| Component | Version |
|---|---|
| Python | 3.12.10 (Windows 11) |
| scikit-learn | 1.9.1 |
| XGBoost | 3.4.1 |
| lifelines | 0.30.3 |
| statsmodels | 0.14.4 |
| NumPy | 2.2.6 |
| pandas | 2.2.2 |
| SciPy | 1.14.1 |
| Lock file | `config/requirements.lock.txt` (SHA-256 begins `f92476e9396ab65f`) |

The lock file still pins scikit-learn 1.5.2, the version used before December 2026. The
executing environment is 1.9.1. That discrepancy is recorded rather than silently
reconciled, because several committed artifacts and the two remaining pickles were
written under 1.5.2 — see *Known limitations*.

Random seed fixed at 42 in `src/config/settings.py`, never varied to obtain a better
score.

## Pipeline stages

From the run at commit `310d715`. The return grid was skipped: it takes roughly three
hours and its inputs had not changed.

| # | Stage | Status | Time |
|---|---|---|---|
| 1 | `run_aspi_return_grid` | skipped | — |
| 2 | `build_prediction_ledger` | ok | 33.1 s |
| 3 | `build_direction_predictions` | ok | 108.2 s |
| 4 | `run_direction_permutation_test` | ok | 241.5 s |
| 5 | `run_landmark_recovery` | ok | 262.2 s |
| 6 | `placebo_randomization_test` | ok | 19.8 s |
| 7 | `compute_label_overlap` | ok | 12.0 s |
| 8 | `build_final_tables` | ok | 1.6 s |
| 9 | `verify_r7_numbers` | ok | 1.6 s |
| 10 | `verify_reported_numbers` | ok | 1.4 s |

Any stage failure aborts the run and exits non-zero; stage 10 did abort an earlier run
on a stale guard, which is how that guard was found.

## Verification

| Check | Result |
|---|---|
| Test suite | **302 passed, 1 skipped, 0 failed** |
| `verify_reported_numbers` | **30/30** headline numbers trace to artifacts |
| `verify_r7_numbers` — identical event sets per target | pass (94 specifications per Y1 horizon, 9 on Y3) |
| `verify_r7_numbers` — ledger vs grid RMSE | pass, 470/470, max abs difference **0.000e+00** |
| `verify_r7_numbers` — duplicate prediction keys | 0 |
| Provenance sidecars | every table artifact has one |

The single skipped test is `test_ledger_counts_are_25_verifiable_and_9_partly_verifiable`
— see *Known limitations*.

## Checksums

Two distinct sets, covering two different stages. Neither subsumes the other.

| Set | Covers | Location |
|---|---|---|
| Raw inputs | the 27 raw downloaded files as retrieved | `docs/data_sources.md` |
| Frozen derived inputs | 7 data artifacts and 10 model pickles the pipeline reads but never rebuilds | `artifacts/results/r7_input_hashes.json` |
| Derived outputs | 139 artifacts the manuscript reads, plus any final PDFs | `artifacts/results/r7_output_hashes.json` |

Output hashes break down as 86 tables, 38 figures, 7 results, 8 superseded. Pass PDF
paths to `scripts/hash_outputs.py` to add the final documents before submission.

**Order matters when regenerating.** The output set hashes `r7_input_hashes.json`, so
run `hash_inputs.py`, commit, then `hash_outputs.py`, commit. Reversed, the output file
records a dirty tree and names a commit it does not describe.

Provenance sidecars are excluded from hashing: they record a retrieval timestamp, so
they differ between otherwise identical runs and would make every manifest look changed.

A changed output hash against an unchanged commit means an artifact was edited by hand
rather than regenerated.

**The input count does not match the specification, and was not made to.** The change
specification refers to "the 11 hashes in `r7_input_hashes.json`". `scripts/hash_inputs.py`
finds 7 frozen data artifacts — `dataset`, `market`, `market_feats`, `sp500`,
`feature_spec`, `frozen_baseline`, `aspi_expected_return_market_only` — and 10 model
pickles in `artifacts/models/`. Neither group is 11, and the specification's set cannot be
reconstructed from the code. The counts are reported as found; padding or trimming either
group to reach 11 would make the file agree with the specification and disagree with the
repository. `tests/test_input_hashes_r8.py` asserts no pipeline stage writes anything the
list calls frozen, which is the property that would actually be worth catching.

The model pickles are hashed and never loaded: they were written under scikit-learn 1.5.2
against an environment now running 1.9.1, and R7 forbids unpickling them.

## Known limitations

These are recorded because a manifest that only lists successes is not a manifest.

1. **Y2 is ledger-backed, by a one-off extraction rather than a refit.** The ledger now
   carries all seven targets, and all 18 abnormal-turnover ΔRMSE values reconcile against
   `verdict_table.parquet` at max |diff| 0.000e+00, checked on every run by
   `verify_r7_numbers` and by `tests/test_y2_ledger_r8.py`.

   How this was closed matters. The Y2 models cannot be refitted from this repository:
   no Y2 driver script survives, the recorded hyperparameters cover only the three-model
   Y1 grid, and no per-event Y2 predictions existed outside `results_regression.pkl`. A
   rebuild would have had to guess the lost configuration and would have produced numbers
   disagreeing with the published ones. So `tools/extract_legacy_predictions.py` lifted
   the stored arrays out once, in `.venv-extract` under the scikit-learn 1.5.2 that wrote
   them, into `legacy_pickle_predictions.parquet`. No estimator was asked to predict.

   This is a **narrow, recorded waiver of R7**, decided by the project owner. Its scope
   is one script outside the pipeline, run once.

   One structural exception is declared rather than smoothed over: `stacked` scores 24 of
   the 34 held-out Y2 events, because the meta-learner needs a preceding fold to train
   on. Its comparisons use the 24 events it shares with its benchmark, and a test asserts
   its event set is a strict subset — never an event no other model scored.

2. **No pipeline stage reads a pickle.** `verify_reported_numbers.py`, a pipeline stage,
   previously unpickled `results_regression.pkl` at import, under 1.9.1 against a 1.5.2
   file. A test added for Y2 caught it. It now reads `legacy_pickle_predictions.parquet`,
   and its hard-coded absolute repository path is gone. All 30 checks still pass with
   every number unchanged. `tests/test_y2_ledger_r8.py` fails if any stage reads a pickle
   again.

   `splits.pkl` and `results_regression.pkl` remain on disk, hashed in
   `r7_input_hashes.json` and read only by `freeze_baseline.py` and
   `tests/test_volume_target_frozen.py`, neither of which is a pipeline stage.

3. **`freeze_baseline.py` was not rerun.** It unpickles the two files above, and
   regenerating a frozen guard from objects built under a different library version
   defeats its purpose. `dataset.parquet` was not rebuilt, so the Y2 targets the guard
   pins are unchanged and its test passes unchanged — verified rather than regenerated.

4. **The 25-verifiable / 9-partly-verifiable availability split is unavailable.**
   `artifacts/tables/availability_ledger_predictors.csv` covers all 68 predictors but
   carries no verification-status column; that per-feature judgement about source release
   dates was made on branch `revision7-completion` and cannot be derived here without
   inventing it.

5. **No `manuscript/` tree.** RC-02, RC-11 and the whole of Repository Changes 2 depend
   on it. It is deliberately not reconstructed from the V3 PDF: re-typing 119 pages would
   introduce transcription drift into the text the reviewer wants held to one canonical
   source.

See `docs/revision7_changelog.md` for the full R7 and R8 change record, including every
reported value that moved and why.
