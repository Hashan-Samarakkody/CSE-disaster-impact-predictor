"""RC-02, RC-11, RP-01: the manuscript build machinery, tested without the prose.

The chapter sources are not in this checkout. What is here is the machinery they will
be built by, and that machinery has one job worth guarding: it must refuse to produce a
document containing a number it could not resolve. These tests drive it with synthetic
documents, so they are meaningful today and stay meaningful once the real sources land.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from manuscript.build.build import (PLACEHOLDER, UnresolvedPlaceholder, check_numbering,
                                    check_references, find_unresolved, format_number,
                                    load_numbers, resolve_text)

NUMBERS_FILE = ROOT / "manuscript" / "numbers.json"


@pytest.fixture(scope="module")
def numbers() -> dict:
    if not NUMBERS_FILE.exists():
        pytest.skip("run `python -m scripts.build_manuscript_numbers` first")
    return load_numbers()


def test_numbers_file_is_keyed_and_traceable(numbers):
    assert numbers, "numbers.json is empty"
    for key, entry in numbers.items():
        assert "value" in entry, key
        assert entry.get("artifact"), f"{key} does not say where it came from"


def test_a_known_number_resolves(numbers):
    key = next(k for k in numbers if k.endswith("n_events_total"))
    assert resolve_text(f"There are {{N:{key}}} events.", numbers) == "There are 74 events."


def test_an_unknown_number_raises_rather_than_rendering(numbers):
    """The whole point: a missing number must stop the build, not reach the page."""
    with pytest.raises(UnresolvedPlaceholder) as exc:
        resolve_text("value is {N:no.such_key}", numbers)
    assert "no.such_key" in str(exc.value)


def test_find_unresolved_reports_every_problem_not_just_the_first(numbers):
    problems = find_unresolved("{N:missing.one} and {N:missing.two}", numbers)
    assert len(problems) == 2


def test_a_resolved_document_keeps_no_placeholder(numbers):
    key = next(iter(numbers))
    rendered = resolve_text(f"x = {{N:{key}}}", numbers)
    assert not PLACEHOLDER.search(rendered)


def test_missing_table_and_figure_are_refused(numbers):
    for placeholder in ("{T:no_such_table}", "{F:no_such_figure}"):
        with pytest.raises(UnresolvedPlaceholder):
            resolve_text(placeholder, numbers)


def test_existing_figure_resolves(numbers):
    if not (ROOT / "docs" / "figures" / "fig_r7_km_net_recovery.png").exists():
        pytest.skip("run `python -m scripts.make_r7_figures` first")
    assert "FIGURE" in resolve_text("{F:fig_r7_km_net_recovery}", numbers)


def test_existing_table_resolves(numbers):
    if not (ROOT / "artifacts" / "tables"
            / "paper_table_vii_decisions.parquet").exists():
        pytest.skip("run `python -m manuscript.paper.tables_paper` first")
    assert "TABLE" in resolve_text("{T:vii_decisions}", numbers)


def test_numbering_must_be_sequential():
    assert check_numbering("Table 1 then Table 2 then Table 3") == []
    assert check_numbering("Table 1 then Table 3")
    assert check_numbering("Fig. 1, Fig. 2") == []
    assert check_numbering("Fig. 2, Fig. 1")


def test_references_must_balance():
    assert check_references("see [@smith2020]\n\n[@smith2020]: Smith, 2020.") == []
    assert check_references("see [@ghost]")
    assert check_references("[@unused]: Nobody, 2021.")


def test_number_formatting_conventions():
    assert format_number(74) == "74"
    assert format_number([-0.074, 0.309]) == "[-0.074, 0.309]"
    assert format_number(0.041479) == "0.04148"


# --- generated tables (RC-05, RC-11, RP-03) -----------------------------------

def _table(name: str):
    import pandas as pd
    path = ROOT / "artifacts" / "tables" / f"{name}.parquet"
    if not path.exists():
        pytest.skip(f"run the table generators first ({name} missing)")
    return pd.read_parquet(path)


def test_realized_has_four_rows_two_samples_per_series():
    """A3: the 66-event and 61-event turnover statistics never share a row."""
    table = _table("thesis_table_realized")
    assert len(table) == 4
    assert set(table["Sample"]) == {"descriptive", "matched reference"}
    turnover = table[table["Series"] == "Turnover"].set_index("Sample")
    assert int(turnover.loc["descriptive", "n"]) == 66
    assert int(turnover.loc["matched reference", "n"]) == 61


def test_a_statistic_that_does_not_apply_is_marked_not_blank():
    table = _table("thesis_table_realized")
    reference = table[table["Sample"] == "matched reference"]
    assert (reference["Corrado p"] == "n/a").all()
    descriptive = table[table["Sample"] == "descriptive"]
    assert (descriptive["Randomization p"] == "n/a").all()


def test_no_row_mixes_event_sets_within_a_series():
    """Each row carries exactly one n, and the two samples differ where they should."""
    table = _table("thesis_table_realized")
    for series, group in table.groupby("Series"):
        assert group["n"].nunique() == (2 if series == "Turnover" else 1)


def test_survival_headers_are_abbreviated_with_an_expansion():
    """C1/C6: the overrunning headers are abbreviated, not truncated."""
    table = _table("thesis_table_survival_all")
    assert "Rec." in table.columns and "C" in table.columns
    assert "Recoveries" not in table.columns
    from manuscript.build.tables import HEADER_NOTE
    for abbreviation in ("Rec.", "C =", "IBS"):
        assert abbreviation in HEADER_NOTE


def test_recovery_table_excludes_aalen_johansen():
    """RC-07 moved it out of the scored set; it must not come back in a table."""
    table = _table("paper_table_vi_recovery")
    assert not table["Model"].str.contains("aalen", case=False).any()


def test_paper_and_thesis_share_one_decision_table():
    paper = _table("paper_table_vii_decisions")
    thesis = _table("thesis_table_hypotheses")
    import pandas.testing as pdt
    pdt.assert_frame_equal(paper, thesis)
