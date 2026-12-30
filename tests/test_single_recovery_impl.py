"""R8 (RC-01): exactly one live recovery implementation.

The 52-event landmark grid is retired. Live code must read the landmark_recovery_*
artifacts, not the superseded recovery_grid_* ones, so that the study cannot quietly
report numbers from two different cohorts.

Historical mentions in docs/ are deliberately NOT policed: the changelog has to be able
to say what was superseded and why.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SUPERSEDED = (ROOT / "scripts" / "superseded", ROOT / "artifacts" / "superseded")
# The lookbehind matters: landmark_recovery_category_metrics is the REPLACEMENT and
# must not be mistaken for the retired recovery_category_metrics.
RETIRED = re.compile(
    r"(?<!landmark_)(recovery_grid_|recovery_category_metrics"
    r"|recovery_probability_calibration)")


def _live_python_files():
    for folder in ("scripts", "src", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            if any(str(path).startswith(str(s)) for s in SUPERSEDED):
                continue
            if path.name == Path(__file__).name:
                continue
            yield path


def test_no_live_module_reads_a_retired_recovery_artifact():
    offenders = []
    for path in _live_python_files():
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not RETIRED.search(line):
                continue
            # A comment or docstring may name the retired artifact to explain the
            # retirement; a read of it may not.
            if "artifact_file(" in line or "read_parquet(" in line:
                offenders.append(f"{path.relative_to(ROOT)}:{i}: {line.strip()}")
    assert not offenders, "live code still reads retired artifacts:\n" + "\n".join(offenders)


def test_the_retired_script_is_superseded_and_refuses_to_run():
    live = ROOT / "scripts" / "run_recovery_survival_grid.py"
    retired = ROOT / "scripts" / "superseded" / "run_recovery_survival_grid.py"
    assert not live.exists(), "the 52-event grid must not sit in scripts/"
    assert retired.exists()
    body = retired.read_text(encoding="utf-8")
    assert "sys.exit" in body, "the retired script must refuse to run"
    assert "run_landmark_recovery" in body, "it must name its replacement"


def test_retired_artifacts_were_kept_not_deleted():
    folder = ROOT / "artifacts" / "superseded" / "2026-12-22_landmark52"
    assert folder.is_dir()
    assert list(folder.glob("recovery_grid_metrics.parquet")), "keep the old outputs"
    assert (ROOT / "artifacts" / "superseded" / "README.md").exists(), (
        "a superseded folder without a README is an unexplained orphan")


def test_the_replacement_exists_and_is_the_51_event_cohort():
    script = ROOT / "scripts" / "run_landmark_recovery.py"
    assert script.exists()
    labels = ROOT / "src" / "targets" / "landmark_recovery.py"
    assert labels.exists()
    assert "competing_before_entry" in labels.read_text(encoding="utf-8"), (
        "the cohort rule that separates 51 from 52 must be implemented, not assumed")


@pytest.mark.parametrize("name", [
    "landmark_recovery_labels", "landmark_recovery_predictions",
    "landmark_recovery_metrics", "landmark_recovery_fold_support",
    "landmark_recovery_aj_cif",
])
def test_replacement_artifacts_are_present(name):
    assert (ROOT / "artifacts" / "tables" / f"{name}.parquet").exists()
