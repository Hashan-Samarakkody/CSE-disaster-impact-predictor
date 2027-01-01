"""SCSE 2027 paper tables, generated from release artifacts (RP-03).

    python -m manuscript.paper.tables_paper

Every table is a function returning a DataFrame, and every cell traces to an artifact.
No statistic is typed here; a number that cannot be read from an artifact is rendered
"n/a" with the reason, never estimated or carried over from an earlier draft.

The rule these tables exist to enforce (review item A3): **no row may combine statistics
computed on different event sets.** The turnover series has two of them -- 66 events with
a descriptive path, 61 with a matched-date reference -- and the V3 paper put them in one
row. Here they are separate rows, each carrying its own n, and the cells that do not
apply to a row say so.

Outputs go to artifacts/tables/paper_table_*.parquet so they can be inspected and
diffed without building the paper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file

NA = "n/a"
OUT_DIR = ROOT / "artifacts" / "tables"


def _read(name: str, produced_by: str) -> pd.DataFrame:
    path = artifact_file(f"{name}.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{name}.parquet is missing; run `{produced_by}` first")
    return pd.read_parquet(path)


def _fmt(value, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return NA
    return f"{value:.{digits}f}"


def table_ii_fold_design() -> pd.DataFrame:
    """Outer-fold design: train and test date ranges after purging, and held-out counts.

    Dates come from the ledger, which is the only artifact that records which events a
    fold actually scored after purging -- the nominal window would overstate it.
    """
    ledger = _read("prediction_ledger", "python -m scripts.build_prediction_ledger")
    y1 = ledger[ledger["target"] == "Y1_ASPI_5D_Forward_LogReturn_Pct"]

    rows = []
    for fold, group in y1.groupby("fold"):
        dates = pd.to_datetime(group["event_date"])
        rows.append({
            "Fold": str(int(fold)),
            "Test events": int(group["event_id"].nunique()),
            "First test event": dates.min().date().isoformat(),
            "Last test event": dates.max().date().isoformat(),
        })

    table = pd.DataFrame(rows)
    totals = {
        "Fold": "All",
        "Test events": int(y1["event_id"].nunique()),
        "First test event": pd.to_datetime(y1["event_date"]).min().date().isoformat(),
        "Last test event": pd.to_datetime(y1["event_date"]).max().date().isoformat(),
    }
    table = pd.concat([table, pd.DataFrame([totals])], ignore_index=True)

    # The three held-out counts the paper quotes, each from the target that defines it.
    y2 = ledger[ledger["target"] == "Y2_5D_Forward_AbnormalVolume_LogRatio"]
    y3 = ledger[ledger["target"] == "Y3_ASPI_Recovery_Time"]
    table.attrs["held_out"] = {
        "Y1": int(y1["event_id"].nunique()),
        "Y2": int(y2["event_id"].nunique()) if len(y2) else None,
        "Y3": int(y3["event_id"].nunique()) if len(y3) else None,
    }
    table.attrs["note"] = (
        "Events 71-74 are unevaluated: no fold's test window reaches them.")
    return table


def table_iii_realized_response(horizon: int = 5) -> pd.DataFrame:
    """Four rows: descriptive and matched-date reference, for returns and turnover.

    The descriptive rows carry the event-study test statistics. The reference rows carry
    the randomization p-value and placebo interval. Neither set of cells is meaningful
    for the other kind of row, so those cells are "n/a" rather than copied across.
    """
    caar = _read("event_study_caar", "python -m scripts.run_event_study")
    ref = _read("event_study_reference_paths",
                "python -m scripts.placebo_randomization_test")

    rows = []
    for series, label in (("return", "Return"), ("volume", "Turnover")):
        desc = caar[(caar["series"] == series) & (caar["event_time"] == horizon)]
        if len(desc):
            d = desc.iloc[0]
            rows.append({
                "Series": label,
                "Sample": "descriptive",
                "n": int(d["n_events"]),
                "Cumulative abnormal": _fmt(d["caar"], 4),
                "95% CI": f"[{_fmt(d['ci_low'], 4)}, {_fmt(d['ci_high'], 4)}]",
                "Corrado p": _fmt(d["p_corrado"]),
                "Randomization p": NA,
                "Placebo 95% band": NA,
            })

        r = ref[(ref["series"] == series) & (ref["k"] == horizon)]
        if len(r):
            v = r.iloc[0]
            rows.append({
                "Series": label,
                "Sample": "matched reference",
                "n": int(v["n_events"]),
                "Cumulative abnormal": _fmt(v["observed"], 4),
                # A cross-sectional CI on the reference sample is not computed: the
                # placebo band is the reference distribution for this row.
                "95% CI": NA,
                "Corrado p": NA,
                "Randomization p": _fmt(v["p_randomization"]),
                "Placebo 95% band":
                    f"[{_fmt(v['placebo_p025'], 4)}, {_fmt(v['placebo_p975'], 4)}]",
            })

    table = pd.DataFrame(rows)
    table.attrs["note"] = (
        "Descriptive and matched-reference rows score different event sets and are "
        "never combined. Cells that do not apply to a row are n/a, not blank.")
    return table


def table_iv_confirmatory_return(horizon: int = 5, info_set: str = "real_time",
                                 k: int = 10) -> pd.DataFrame:
    """Confirmatory return models, dRMSE against zero, with both naive benchmarks."""
    grid = _read("aspi_grid_metrics", "python -m scripts.run_aspi_return_grid")
    sub = grid[(grid["horizon"] == horizon) & (grid["info_set"] == info_set)
               & (grid["k"] == k)]
    if sub.empty:
        raise ValueError(f"no grid rows for horizon={horizon} {info_set} k={k}")

    zero = sub[sub["model"] == "naive_zero"]
    zero_rmse = float(zero["rmse"].iloc[0]) if len(zero) else float("nan")

    rows = []
    for _, r in sub.sort_values("rmse").iterrows():
        rows.append({
            "Model": str(r["model"]),
            "n": int(r["n"]),
            "RMSE": _fmt(r["rmse"]),
            "ΔRMSE vs zero": _fmt(zero_rmse - float(r["rmse"])),
            "Pooled R²": _fmt(r["pooled_r2"]),
            "Confirmatory": "yes" if bool(r.get("confirmatory", False)) else "no",
        })
    table = pd.DataFrame(rows)
    table.attrs["note"] = (
        "ΔRMSE is the naive-zero RMSE minus the model's, so positive favours the model. "
        "The training-median and market-only benchmarks appear as their own rows rather "
        "than as a separate column, so every number in the column is comparable.")
    return table


def table_vi_recovery() -> pd.DataFrame:
    """Recovery duration models. Aalen-Johansen is absent by design (RC-07)."""
    metrics = _read("landmark_recovery_metrics",
                    "python -m scripts.run_landmark_recovery")
    if metrics["model"].astype(str).str.contains("aalen", case=False).any():
        raise ValueError(
            "Aalen-Johansen is in the IBS table; RC-07 moved it to "
            "landmark_recovery_aj_cif.parquet for descriptive use only")

    rows = []
    for _, r in metrics.iterrows():
        rows.append({
            "Model": str(r["model"]),
            "n": int(r["n"]),
            "Recoveries": int(r["n_recovered"]),
            "Harrell C": _fmt(r["c_index"]),
            "C 95% CI": f"[{_fmt(r['c_index_ci_low'])}, {_fmt(r['c_index_ci_high'])}]",
            "IBS 10-90": _fmt(r["ibs_10_90"], 4),
            "IBS 10-30": _fmt(r["ibs_10_30"], 4) if "ibs_10_30" in metrics.columns else NA,
        })
    table = pd.DataFrame(rows)
    table.attrs["note"] = (
        "IBS 10-90 is the pre-declared primary; 10-30 is supplementary and shown because "
        "support thins beyond session 30. Aalen-Johansen is descriptive only and is not "
        "scored here.")
    return table


def table_vii_decisions() -> pd.DataFrame:
    """Hypothesis decisions. The wording is fixed by review item A5 and not softened."""
    decisions = [
        ("H0a", "Return predictability vs benchmarks",
         "No reliable improvement demonstrated"),
        ("H0b", "Turnover predictability vs benchmarks",
         "Nominal improvement vs zero only; not vs mean (exploratory)"),
        ("H0c", "Recovery-time discrimination",
         "No reliable improvement demonstrated"),
        ("H0d", "Direction classification",
         "Nominal exploratory signal; no confirmation"),
    ]
    table = pd.DataFrame(
        [{"Hypothesis": h, "Target": t, "Decision": d} for h, t, d in decisions])
    table.attrs["note"] = (
        "Decisions are stated in the reviewer's words. 'Nominal' means unadjusted for "
        "the selection implicit in reporting the best of several specifications.")
    return table


TABLES = {
    "ii_fold_design": table_ii_fold_design,
    "iii_realized_response": table_iii_realized_response,
    "iv_confirmatory_return": table_iv_confirmatory_return,
    "vi_recovery": table_vi_recovery,
    "vii_decisions": table_vii_decisions,
}


def main() -> None:
    # Table headers carry the characters the paper prints, such as the delta and the
    # squared sign. A Windows console defaults to cp1252 and would abort on them, so
    # the stream is widened rather than the headers narrowed.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        try:
            table = build()
        except (FileNotFoundError, ValueError) as exc:
            print(f"SKIP paper_table_{name}: {exc}")
            continue
        path = OUT_DIR / f"paper_table_{name}.parquet"
        table.to_parquet(path, index=False)
        print(f"wrote {path.name} ({len(table)} rows)")
        if table.attrs.get("note"):
            print(f"  note: {table.attrs['note']}")


if __name__ == "__main__":
    main()
