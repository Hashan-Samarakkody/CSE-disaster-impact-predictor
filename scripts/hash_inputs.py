"""SHA-256 the frozen derived inputs the release pipeline consumes (RC-03).

    python -m scripts.hash_inputs

Three checksum sets exist in this repository and none subsumes another:

    docs/data_sources.md          27 raw downloaded files, as retrieved
    artifacts/results/r7_input_hashes.json   THIS FILE: derived artifacts the release
                                  pipeline reads but no pipeline stage writes
    artifacts/results/r7_output_hashes.json  everything the pipeline produces

A frozen derived input is an artifact built during an earlier data-preparation phase and
then held fixed: no stage in scripts/run_all.py regenerates it, so a change to one is a
change to the study's inputs rather than to its results. That is exactly the kind of
change a checksum should make loud.

Membership is listed explicitly below rather than discovered by scanning, because a
producer written with an f-string name is invisible to a scan, and a generated artifact
silently reclassified as an input would make this file assert the opposite of the truth.
tests/test_input_hashes_r8.py checks the list stays correct: no pipeline stage may write
any member, and every member must exist.

Note on the count: the change specification refers to "the 11 hashes in
r7_input_hashes.json". Applying the membership rule above gives 9 data inputs, not 11,
plus 10 model pickles. Two further artifacts that look like inputs, aspi_grid_metrics and
prediction_ledger, are excluded because pipeline stages write them: run_aspi_return_grid
and build_prediction_ledger. They are outputs that happen to be expensive to rebuild, and
calling them frozen would make this file assert the opposite of the truth.

The counts are reported as found. Do not pad or trim either group to reach 11 without
saying which artifacts moved and why; tests/test_input_hashes_r8.py fails if a listed
input is written by any stage.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Derived data the pipeline reads and never rebuilds. Each entry notes what depends on
# it, so a future reader can tell what a changed hash would invalidate.
DATA_INPUTS = {
    "artifacts/tables/dataset.parquet":
        "74 events with targets and predictors; read by every modelling stage",
    "artifacts/tables/market.parquet":
        "ASPI daily series underlying the return grid",
    "artifacts/tables/market_feats.parquet":
        "daily market features; the event study and placebo analyses read it",
    "artifacts/tables/sp500.parquet":
        "market factor for the single-index abnormal-return model",
    "artifacts/results/feature_spec.json":
        "the frozen real-time and ex-post information sets",
    "artifacts/results/frozen_baseline.json":
        "the Y2 turnover guard; test_volume_target_frozen.py compares against it",
    "artifacts/tables/aspi_expected_return_market_only.parquet":
        "market-only expected returns used as a benchmark in the return grid",
    "artifacts/tables/event_study_caar.parquet":
        "CAAR/CAAV with the event-study test statistics; written by run_event_study.py, "
        "which is not a pipeline stage, and read by placebo_randomization_test",
    "artifacts/tables/verdict_table.parquet":
        "model-versus-benchmark verdicts including the 18 Y2 turnover rows; written by "
        "patch_mlp_tier.py, which is not a pipeline stage, and read by build_final_tables",
}

# Model objects carried over from the earlier phase. Separated because R7 forbids loading
# them: they were written under scikit-learn 1.5.2 and the environment now runs 1.9.1.
# They are hashed so their presence is recorded, never unpickled.
MODEL_INPUTS = "artifacts/models"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    entries: dict[str, dict] = {}
    missing = []
    for rel, note in DATA_INPUTS.items():
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
            continue
        entries[rel] = {"group": "data", "sha256": sha256(path),
                        "bytes": path.stat().st_size, "note": note}

    models_dir = ROOT / MODEL_INPUTS
    if models_dir.exists():
        for path in sorted(models_dir.glob("*.pkl")):
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            entries[rel] = {
                "group": "model_pickle", "sha256": sha256(path),
                "bytes": path.stat().st_size,
                "note": "hashed, never loaded: written under scikit-learn 1.5.2 (R7)"}

    n_data = sum(1 for m in entries.values() if m["group"] == "data")
    n_models = len(entries) - n_data
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git("rev-parse", "HEAD"),
        "commit_short": _git("rev-parse", "--short", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "n_inputs": len(entries),
        "n_data_inputs": n_data,
        "n_model_pickles": n_models,
        "missing": missing,
        "specification_note": (
            "The change specification refers to 11 hashes. The membership rule -- read by "
            "the release pipeline, written by no pipeline stage -- yields "
            f"{n_data} data inputs and {n_models} model pickles. aspi_grid_metrics and "
            "prediction_ledger are excluded despite looking like inputs, because "
            "run_aspi_return_grid and build_prediction_ledger write them."
        ),
        "inputs": entries,
    }
    out = ROOT / "artifacts" / "results" / "r7_input_hashes.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    print(f"wrote {out.relative_to(ROOT)}: {len(entries)} inputs "
          f"({n_data} data, {n_models} model pickles) at {payload['commit_short']}")
    if missing:
        print(f"  MISSING, not hashed: {missing}")
    if not payload["working_tree_clean"]:
        print("  NOTE: working tree is dirty, so these hashes do not describe a commit")


if __name__ == "__main__":
    main()
