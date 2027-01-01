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
