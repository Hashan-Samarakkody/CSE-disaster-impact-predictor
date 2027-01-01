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


# A model that structurally cannot score every fold, with the reason. A model listed
# here must still score a SUBSET of the target's full event set -- never an event the
# others did not score -- and its comparisons are made on the events it shares with its
# benchmark. Anything else is a defect, not an exception.
STRUCTURAL_SUBSETS = {
    ("Y2_5D_Forward_AbnormalVolume_LogRatio", "stacked"):
        "the meta-learner needs a preceding fold to train on, so it has no fold-0 "
        "predictions",
}


def verify_event_sets(ledger: pd.DataFrame) -> None:
    """Every specification for a target must score the same event IDs, bar declared
    structural subsets, which must still be subsets."""
    print("\n--- identical event sets per target (A7) ---")
    for target, g in ledger.groupby("target"):
        per_spec = g.groupby(SPEC_KEYS)["event_id"].apply(lambda s: frozenset(s))
        declared = {model for (tgt, model) in STRUCTURAL_SUBSETS if tgt == target}
        main = {spec: ids for spec, ids in per_spec.items()
                if spec[SPEC_KEYS.index("model")] not in declared}
        distinct = set(main.values())
        check(f"{target}: {len(main)} specifications share one event set",
              len(distinct) == 1,
              "" if len(distinct) == 1 else f"{len(distinct)} different sets")

        if not declared or len(distinct) != 1:
            continue
        full = next(iter(distinct))
        for spec, ids in per_spec.items():
            model = spec[SPEC_KEYS.index("model")]
            if model not in declared:
                continue
            reason = STRUCTURAL_SUBSETS[(target, model)]
            check(f"{target}: {model} scores a subset of the full event set",
                  ids < full,
                  f"{len(ids)} of {len(full)} events -- {reason}" if ids < full else
                  f"{len(ids - full)} event(s) no other specification scored")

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


def reconcile_y2_with_verdicts(ledger: pd.DataFrame) -> dict:
    """Every Y2 delta in verdict_table must be reproducible from the ledger (RC-09).

    Each comparison is recomputed on the events both sides actually scored. `stacked`
    has 24, not 34, so pooling it against a 34-event benchmark would manufacture a
    difference that no model produced.
    """
    print("\n--- Y2 reconciliation ---")
    y2_col = "Y2_5D_Forward_AbnormalVolume_LogRatio"
    y2 = ledger[ledger["target"] == y2_col]
    verdicts = pd.read_parquet(artifact_file("verdict_table.parquet"))
    verdicts = verdicts[verdicts["target"] == y2_col]

    if y2.empty:
        check("Y2 is ledger-backed", False,
              "no Y2 rows in the ledger; run tools/extract_y2_predictions.py")
        return {"y2_comparisons": 0, "y2_max_abs_diff": None}

    def rmse(a, b):
        return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))

    worst, n_checked, mismatches = 0.0, 0, []
    for _, row in verdicts.iterrows():
        model = y2[y2["model"] == row["model"]].set_index("event_id").sort_index()
        bench = y2[y2["model"] == row["baseline"]].set_index("event_id").sort_index()
        if model.empty or bench.empty:
            mismatches.append(f"{row['model']} vs {row['baseline']}: absent from ledger")
            continue
        common = model.index.intersection(bench.index)
        model, bench = model.loc[common], bench.loc[common]
        delta = (rmse(model["y_true"], bench["y_pred"])
                 - rmse(model["y_true"], model["y_pred"]))
        diff = abs(delta - float(row["delta_rmse"]))
        worst = max(worst, diff)
        n_checked += 1
        if diff > 1e-9:
            mismatches.append(
                f"{row['model']} vs {row['baseline']}: ledger {delta:+.6f} "
                f"vs table {row['delta_rmse']:+.6f}")

    print(f"  {n_checked} of {len(verdicts)} Y2 comparisons recomputed, "
          f"max |diff| = {worst:.3e}")
    check("Y2 deltas reconcile with verdict_table", not mismatches,
          "; ".join(mismatches[:3]) if mismatches else f"max |diff| {worst:.2e}")
    return {"y2_comparisons": n_checked, "y2_max_abs_diff": worst,
            "y2_mismatches": mismatches}


def main() -> None:
    ledger = pd.read_parquet(artifact_file("prediction_ledger.parquet"))
    print(f"prediction_ledger.parquet: {len(ledger)} rows, "
          f"{ledger['target'].nunique()} targets")

    verify_event_sets(ledger)
    reconciliation = reconcile_with_grid(ledger)
    coverage = report_coverage(ledger)
    y2 = reconcile_y2_with_verdicts(ledger)

    numbers = {
        "ledger_rows": int(len(ledger)),
        "ledger_events": int(ledger["event_id"].nunique()),
        **reconciliation,
        **coverage,
        **y2,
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
