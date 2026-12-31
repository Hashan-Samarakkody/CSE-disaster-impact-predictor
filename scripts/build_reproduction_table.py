"""Appendix K reproduction table (RC-10 / review items B2, B4).

    python -m scripts.build_reproduction_table

Collects, in one table, what an independent reader can check and what it says today:

  audit        every CHECK line the reviewer's two audit tools raise against the
               submitted PDFs, with the tool that raised it (docs/audit/)
  fold         per-fold training and test support for the landmark recovery analysis,
               from landmark_recovery_fold_support.parquet
  event_set    the identical-event-set and ledger reconciliation results, from
               artifacts/results/r7_numbers.json

Findings are copied, not judged. An audit line stays `open` here however stale it looks:
the audit outputs under docs/audit/ were produced against specific PDFs, and this script
cannot know whether those PDFs have since been rebuilt. Rerun the audit tools and this
script together, or the table describes a document that no longer exists.

Writes artifacts/tables/reproduction_appendix_k.{parquet,csv}.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file, save_frame

AUDIT_FILES = {
    "thesis_release_audit": ROOT / "docs" / "audit" / "thesis_release_audit.txt",
    "conference_release_audit": ROOT / "docs" / "audit" / "paper"
                                / "conference_release_audit.txt",
}


def _audit_rows() -> list[dict]:
    rows = []
    for tool, path in AUDIT_FILES.items():
        if not path.exists():
            rows.append({"section": "audit", "source": tool, "item": "(not run)",
                         "detail": f"{path.relative_to(ROOT)} is absent",
                         "status": "unavailable"})
            continue
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        checks = [line.strip()[len("CHECK:"):].strip()
                  for line in text.splitlines() if line.strip().startswith("CHECK:")]
        for check in checks:
            item, _, detail = check.partition(":")
            rows.append({"section": "audit", "source": tool, "item": item.strip(),
                         "detail": detail.strip(), "status": "open"})
        if not checks:
            rows.append({"section": "audit", "source": tool, "item": "no findings",
                         "detail": "the tool raised no CHECK line", "status": "clear"})
    return rows


def _fold_rows() -> list[dict]:
    path = artifact_file("landmark_recovery_fold_support.parquet")
    if not path.exists():
        return [{"section": "fold", "source": "landmark_recovery_fold_support",
                 "item": "(not built)",
                 "detail": "run `python -m scripts.run_landmark_recovery`",
                 "status": "unavailable"}]
    support = pd.read_parquet(path)
    key_cols = [c for c in ("fold", "split", "arm") if c in support.columns]
    count_cols = [c for c in support.columns if c not in key_cols]
    rows = []
    for _, r in support.iterrows():
        label = ", ".join(f"{c}={r[c]}" for c in key_cols)
        detail = "; ".join(f"{c}={r[c]}" for c in count_cols)
        rows.append({"section": "fold", "source": "landmark_recovery_fold_support",
                     "item": label or "support", "detail": detail, "status": "reported"})
    return rows


def _event_set_rows() -> list[dict]:
    path = ROOT / "artifacts" / "results" / "r7_numbers.json"
    if not path.exists():
        return [{"section": "event_set", "source": "verify_r7_numbers",
                 "item": "(not run)",
                 "detail": "run `python -m scripts.verify_r7_numbers`",
                 "status": "unavailable"}]
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            detail = json.dumps(value, default=str)
            detail = detail if len(detail) <= 300 else detail[:297] + "..."
        else:
            detail = str(value)
        rows.append({"section": "event_set", "source": "verify_r7_numbers",
                     "item": key, "detail": detail, "status": "reported"})
    return rows


def main() -> None:
    rows = _audit_rows() + _fold_rows() + _event_set_rows()
    table = pd.DataFrame(rows, columns=["section", "source", "item", "detail", "status"])

    save_frame(table, "reproduction_appendix_k",
               "Appendix K reproduction ledger: audit findings against the submitted "
               "PDFs, per-fold landmark support, and the event-set verification result. "
               "Audit findings are copied verbatim from docs/audit/ and are only as "
               "current as the run that produced those files.")
    csv_path = ROOT / "artifacts" / "tables" / "reproduction_appendix_k.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8")

    counts = table.groupby(["section", "status"]).size()
    print(f"reproduction_appendix_k: {len(table)} rows")
    for (section, status), n in counts.items():
        print(f"  {section:<10} {status:<12} {n}")
    print(f"wrote {csv_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
