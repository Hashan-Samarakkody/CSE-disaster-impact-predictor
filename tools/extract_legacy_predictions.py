"""Export the per-event predictions trapped in results_regression.pkl (RC-09).

    .venv-extract/Scripts/python.exe tools/extract_legacy_predictions.py

Why this exists
---------------
`prediction_ledger.parquet` is meant to be the single authoritative per-event export
(review item A1). It covers the five Y1 horizons and Y3 but not
Y2_5D_Forward_AbnormalVolume_LogRatio, so the 18 abnormal-turnover dRMSE values the
manuscript reports could not be reconciled against it.

Refitting Y2 is not possible from this repository: no Y2 driver script survives, the
recorded hyperparameters cover only the three-model Y1 grid, and no per-event Y2
predictions exist outside this pickle. A rebuild would have to guess the lost
configuration and would produce numbers that disagree with the published ones.

So the arrays are lifted out of the pickle instead, once, into a plain parquet that the
rest of the pipeline can read forever after without touching a pickle again.

Why a separate interpreter
--------------------------
R7 forbids loading pickles not created in the current session. This is a deliberate,
narrow waiver of that rule, recorded in the changelog and decided by the project owner:

  * It runs only in .venv-extract, which pins scikit-learn 1.5.2, the version that wrote
    the file. The analysis environment runs 1.9.1 and never loads it.
  * It reads only y_true, y_pred and fold labels -- plain arrays. No estimator is ever
    asked to predict, so no model behaviour crosses the version boundary.
  * It writes a parquet. After this runs once, nothing downstream needs the pickle.

The output is an input to build_prediction_ledger.py, not a result. If it is ever
regenerated and the numbers move, that is a finding, and tests/test_y2_ledger_r8.py will
say so by comparing the ledger against verdict_table.parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PICKLE = ROOT / "artifacts" / "models" / "results_regression.pkl"
OUT = ROOT / "artifacts" / "tables" / "legacy_pickle_predictions.parquet"
TARGETS = ("Y2_5D_Forward_AbnormalVolume_LogRatio",
           "Y1_ASPI_5D_Forward_LogReturn_Pct")


def _check_interpreter() -> None:
    try:
        import sklearn
    except ImportError:
        sys.exit("scikit-learn is not installed here; use .venv-extract")
    if not sklearn.__version__.startswith("1.5"):
        sys.exit(
            f"This interpreter runs scikit-learn {sklearn.__version__}. The pickle was "
            "written under 1.5.2 and must be read by a matching version:\n"
            "    .venv-extract/Scripts/python.exe tools/extract_legacy_predictions.py"
        )


def main() -> None:
    _check_interpreter()
    if not PICKLE.exists():
        sys.exit(f"{PICKLE.relative_to(ROOT)} is absent; nothing to extract")

    import pickle

    with PICKLE.open("rb") as fh:
        results = pickle.load(fh)

    rows = []
    for model, by_target in results.items():
        if not isinstance(by_target, dict):
            continue
        for target in TARGETS:
            if target not in by_target:
                continue
            rows.extend(_rows_for(model, target, by_target[target]))

    if not rows:
        sys.exit(f"no {TARGETS} entries found in the pickle")

    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)

    # Written by hand rather than through save_frame, which lives in the analysis
    # environment this interpreter deliberately is not.
    import json
    import sklearn
    provenance = {
        "script": "tools/extract_legacy_predictions.py",
        "source": "artifacts/models/results_regression.pkl",
        "sklearn_version_used_to_read": sklearn.__version__,
        "targets": list(TARGETS),
        "n_rows": len(df),
        "note": (
            "A one-off extraction of y_true/y_pred/fold arrays from the legacy pickle, "
            "run in .venv-extract under the scikit-learn version that wrote it. No "
            "estimator was asked to predict; no pickle is read anywhere in the pipeline. "
            "A narrow, recorded waiver of R7, decided by the project owner, taken "
            "because the Y2 models cannot be refitted from this repository."
        ),
    }
    OUT.with_suffix("").with_suffix(".provenance.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")

    print(f"wrote {OUT.relative_to(ROOT)}: {len(df)} rows, "
          f"{df['model'].nunique()} models, {df['target'].nunique()} targets")
    for (target, model), sub in df.groupby(["target", "model"]):
        rmse = float(np.sqrt(np.mean((sub["y_true"] - sub["y_pred"]) ** 2)))
        print(f"  {target[:3]} {model:<16} n={len(sub):>3}  pooled RMSE={rmse:.6f}")


def _rows_for(model, target, store) -> list[dict]:
        rows = []
        y_true_folds = store["y_true"]
        y_pred_folds = store["y_pred"]
        folds = store.get("folds")
        # The ensemble and stacked stores carry None fold ids. Position in the list is
        # still the chronological fold order, which is what run_headline_confirmation.py
        # relies on; relabel rather than drop the model.
        if not folds or any(f is None for f in folds):
            folds = list(range(len(y_true_folds)))

        for fold, y_true, y_pred in zip(folds, y_true_folds, y_pred_folds):
            y_true = np.asarray(y_true, dtype=float)
            y_pred = np.asarray(y_pred, dtype=float)
            if y_true.shape != y_pred.shape:
                sys.exit(f"{model}/{target}: fold {fold} has {y_true.shape} truths "
                         f"and {y_pred.shape} predictions")
            for position, (t, p) in enumerate(zip(y_true, y_pred)):
                rows.append({"target": str(target), "model": str(model),
                             "fold": int(fold), "position_in_fold": position,
                             "y_true": float(t), "y_pred": float(p)})
        return rows


if __name__ == "__main__":
    main()
