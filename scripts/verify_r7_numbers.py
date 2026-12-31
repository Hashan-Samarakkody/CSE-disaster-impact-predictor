"""Release number verification against the canonical prediction ledger (RC-09).

Three jobs:

1. Same event sets. Reviewer A7 asks that each model and its benchmarks be scored on
   identical event IDs per target. A paired bootstrap on unequal event sets is not a
   paired comparison, so this is a precondition for every interval in the study.
2. Ledger-derived metrics reconcile with the exported grid metrics.
3. Export the verified numbers to artifacts/results/r7_numbers.json, which the
   manuscript build resolves placeholders from (no typed statistics).

Loads no pickle. Exits non-zero on any failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file

SPEC_KEYS = ["horizon", "info_set", "k", "model"]
FAILURES: list[str] = []


def check(label: str, ok: bool, detail: str = "") -> bool:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILURES.append(f"{label}{': ' + detail if detail else ''}")
    return ok


def verify_event_sets(ledger: pd.DataFrame) -> None:
    """Every specification for a target must score exactly the same event IDs."""
    print("\n--- identical event sets per target (A7) ---")
    for target, g in ledger.groupby("target"):
        per_spec = g.groupby(SPEC_KEYS)["event_id"].apply(lambda s: frozenset(s))
        distinct = set(per_spec)
        check(f"{target}: {len(per_spec)} specifications share one event set",
              len(distinct) == 1,
              "" if len(distinct) == 1 else f"{len(distinct)} different sets")

    print("\n--- benchmarks scored on the model's own events ---")
    # The hazard is PARTIAL coverage: a benchmark present for some scored events and
    # absent for others silently unpairs the comparison. A benchmark that is wholly
    # absent is a declared design choice, not a defect - Y3 has no zero benchmark
    # because a predicted recovery time of zero sessions is not meaningful
    # (dissertation, Appendix I).
    bench_cols = ["bench_zero", "bench_train_mean", "bench_train_median"]
    for target, g in ledger.groupby("target"):
        partial = [c for c in bench_cols if g[c].isna().any() and g[c].notna().any()]
        absent = [c for c in bench_cols if g[c].isna().all()]
        check(f"{target}: no benchmark is partially scored",
              not partial, f"partial coverage in {partial}" if partial else
              (f"not applicable here: {absent}" if absent else ""))

    print("\n--- no duplicate prediction keys ---")
    dup = ledger.duplicated(subset=["target", *SPEC_KEYS, "fold", "event_id"]).sum()
    check("ledger has no duplicate (target, spec, fold, event) key", int(dup) == 0,
          f"{int(dup)} duplicates")


def reconcile_with_grid(ledger: pd.DataFrame) -> dict:
    """Recompute RMSE per specification from the ledger and compare with the grid."""
    print("\n--- ledger vs grid metrics ---")
    rows = []
    for key, g in ledger[ledger["target"].str.startswith("Y1")].groupby(SPEC_KEYS):
        y, p = g["y_true"].to_numpy(float), g["y_pred"].to_numpy(float)
        rows.append({**dict(zip(SPEC_KEYS, key)), "n": len(g),
                     "rmse_ledger": float(np.sqrt(np.mean((y - p) ** 2)))})
    recomputed = pd.DataFrame(rows)

    grid = pd.read_parquet(artifact_file("aspi_grid_metrics.parquet"))
    merged = recomputed.merge(grid[[*SPEC_KEYS, "rmse"]], on=SPEC_KEYS, how="inner")
    merged["diff"] = (merged["rmse_ledger"] - merged["rmse"]).abs()
    worst = float(merged["diff"].max()) if len(merged) else float("nan")

    check(f"{len(merged)} specifications reconcile within 1e-6",
          len(merged) > 0 and worst < 1e-6, f"max |diff| {worst:.3e}")
    check("every grid specification is present in the ledger",
          len(merged) == len(grid), f"{len(merged)} of {len(grid)}")
    return {"n_specifications_reconciled": int(len(merged)),
            "max_abs_rmse_difference": worst}


def report_coverage(ledger: pd.DataFrame) -> dict:
    """State plainly which targets the canonical ledger does and does not cover."""
    print("\n--- ledger coverage ---")
    covered = sorted(ledger["target"].unique())
    verdicts = pd.read_parquet(artifact_file("verdict_table.parquet"))
    uncovered = sorted(set(verdicts["target"]) - set(covered))

    print(f"  covered by the ledger: {len(covered)} targets")
    for t in uncovered:
        n = int((verdicts["target"] == t).sum())
        print(f"  NOT ledger-backed: {t} ({n} comparisons in verdict_table.parquet)")
    # Not a failure: it is a documented limitation of the canonical export, reported so
    # that a reader does not assume every quoted delta is ledger-reconcilable.
    check("ledger coverage reported", True,
          f"{len(uncovered)} target(s) outside the ledger")
    return {"targets_in_ledger": covered, "targets_not_in_ledger": uncovered}


def main() -> None:
    ledger = pd.read_parquet(artifact_file("prediction_ledger.parquet"))
    print(f"prediction_ledger.parquet: {len(ledger)} rows, "
          f"{ledger['target'].nunique()} targets")

    verify_event_sets(ledger)
    reconciliation = reconcile_with_grid(ledger)
    coverage = report_coverage(ledger)

    numbers = {
        "ledger_rows": int(len(ledger)),
        "ledger_events": int(ledger["event_id"].nunique()),
        **reconciliation,
        **coverage,
    }
    out = artifact_file("r7_numbers.json")
    out.write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    print(f"\nwrote {out.name}")

    if FAILURES:
        print(f"\n{len(FAILURES)} FAILURE(S):")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
