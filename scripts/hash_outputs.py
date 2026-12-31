"""SHA-256 every artifact the manuscript reads, plus any final PDFs (RC-03).

    python -m scripts.hash_outputs
    python -m scripts.hash_outputs Samarakkodi_Thesis_v5.pdf SCSE2027_submission.pdf

Writes artifacts/results/r7_output_hashes.json. Hashing happens after the pipeline, so
a changed hash with an unchanged commit means an artifact was edited by hand rather
than regenerated — which is the thing a release manifest exists to make visible.

Run order: this set hashes artifacts/results/r7_input_hashes.json, so generate and
commit that file first (python -m scripts.hash_inputs). Reversed, this file records a
dirty working tree and names a commit it does not describe.

Scope note: these are OUTPUT hashes. The 27 raw-file checksums in docs/data_sources.md
cover the raw downloads; they are a different set covering a different stage.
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

from src.utils.artifact_store import artifact_file

# Every group the manuscript or the reviewer's audit tools read.
GROUPS = {
    "tables": [ROOT / "artifacts" / "tables", ("*.parquet", "*.csv")],
    "results": [ROOT / "artifacts" / "results", ("*.json",)],
    "figures": [ROOT / "docs" / "figures", ("*.png",)],
    "superseded": [ROOT / "artifacts" / "superseded", ("*.parquet",)],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def main(pdf_args: list[str]) -> None:
    out = artifact_file("r7_output_hashes.json")
    entries: dict[str, dict] = {}
    for group, (folder, patterns) in GROUPS.items():
        if not folder.exists():
            continue
        files = sorted({p for pat in patterns for p in folder.rglob(pat)})
        for path in files:
            # Provenance sidecars record a retrieval time, so they differ between
            # otherwise identical runs and would make every manifest look changed.
            if path.name.endswith(".provenance.json"):
                continue
            # The manifest cannot hash itself: any hash recorded here is taken before
            # the file is written, so the entry could never verify.
            if path == out:
                continue
            entries[str(path.relative_to(ROOT)).replace("\\", "/")] = {
                "group": group, "sha256": sha256(path), "bytes": path.stat().st_size}

    missing = []
    for arg in pdf_args:
        path = Path(arg)
        if not path.is_absolute():
            path = ROOT / arg
        if not path.exists():
            missing.append(arg)
            continue
        entries[path.name] = {"group": "pdf", "sha256": sha256(path),
                              "bytes": path.stat().st_size}

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git("rev-parse", "HEAD"),
        "commit_short": _git("rev-parse", "--short", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "n_artifacts": len(entries),
        "artifacts": entries,
    }
    out.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    by_group: dict[str, int] = {}
    for meta in entries.values():
        by_group[meta["group"]] = by_group.get(meta["group"], 0) + 1
    print(f"wrote {out.name}: {len(entries)} artifacts at {payload['commit_short']}")
    for group in sorted(by_group):
        print(f"  {group:<12} {by_group[group]}")
    if not payload["working_tree_clean"]:
        print("  NOTE: working tree is dirty, so these hashes do not describe a commit")
    for arg in missing:
        print(f"  NOTE: PDF not found, not hashed: {arg}")


if __name__ == "__main__":
    main(sys.argv[1:])
