"""Thesis tables, generated from release artifacts (RC-05, RC-11).

    python -m manuscript.build.tables

The paper and the thesis report the same study, so where a table is the same table it is
generated once and imported, not written twice. `realized` is the thesis form of the
paper's Table III; both come from `manuscript.paper.tables_paper`, which is what stops
the two documents drifting apart -- the failure review item A1 is about.

`survival_all` is thesis-only and carries the C1/C6 header fix: "Recoveries" and
"Harrell C" overran their columns in the V3 layout, so they are abbreviated with the
expansion given in the table note rather than silently truncated.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from manuscript.paper.tables_paper import (_fmt, _read, table_iii_realized_response,
                                           table_vii_decisions)

OUT_DIR = ROOT / "artifacts" / "tables"

# C1/C6: the headers that overran. Abbreviation plus an expansion in the note beats a
# truncated header, which is unreadable, or a wider column, which breaks the page.
HEADER_NOTE = ("Rec. = recoveries observed. C = Harrell's concordance, with its 95% "
               "confidence interval. IBS = integrated Brier score over the stated "
               "session range.")


def realized(horizon: int = 5) -> pd.DataFrame:
    """Realized response: four rows, descriptive and matched reference per series."""
    return table_iii_realized_response(horizon=horizon)


def survival_all() -> pd.DataFrame:
    """Every recovery model on one page, with headers that fit the column widths."""
    metrics = _read("landmark_recovery_metrics",
                    "python -m scripts.run_landmark_recovery")
    rows = []
    for _, r in metrics.iterrows():
        rows.append({
            "Model": str(r["model"]),
            "N": int(r["n"]),
            "Rec.": int(r["n_recovered"]),
            "C": _fmt(r["c_index"]),
            "C 95% CI": f"[{_fmt(r['c_index_ci_low'])}, {_fmt(r['c_index_ci_high'])}]",
            "IBS 10-90": _fmt(r["ibs_10_90"], 4),
            "IBS 10-30": (_fmt(r["ibs_10_30"], 4)
                          if "ibs_10_30" in metrics.columns else "n/a"),
        })
    table = pd.DataFrame(rows)
    table.attrs["note"] = HEADER_NOTE
    return table


def hypotheses() -> pd.DataFrame:
    """Decision table, shared verbatim with the paper so the two cannot disagree."""
    return table_vii_decisions()


TABLES = {
    "realized": realized,
    "survival_all": survival_all,
    "hypotheses": hypotheses,
}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in TABLES.items():
        try:
            table = build()
        except (FileNotFoundError, ValueError) as exc:
            print(f"SKIP thesis_table_{name}: {exc}")
            continue
        path = OUT_DIR / f"thesis_table_{name}.parquet"
        table.to_parquet(path, index=False)
        print(f"wrote {path.name} ({len(table)} rows)")
        if table.attrs.get("note"):
            print(f"  note: {table.attrs['note']}")


if __name__ == "__main__":
    main()
