"""R8 (RC-04): the real-time information set must contain nothing finalised later.

Reviewer A2 accepts the partition but asks for it to be guarded by a test rather than
asserted in prose. These checks read the exported spec and ledger; they do not re-derive
the partition, so a failure here means the pipeline is wrong, not the test.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]

# Classes of predictor that cannot be known at the prediction origin.
WORLD_BANK_ANNUAL = {"gdp_growth_pct", "inflation_cpi_pct", "macro_available"}
FINALISED_SEVERITY = {
    "financial_damage", "financial_damage_observed", "log_financial_damage",
    "population_affected", "log_population_affected", "total_deaths",
    "deaths_available", "no_homeless", "homeless_available", "damage_to_gdp",
    "mag_area_km2", "mag_wind_kph", "mag_area_available", "mag_wind_available",
    "log_damage_x_flood",
}
ELECTION = {"days_to_election", "election_within_5d"}


@pytest.fixture(scope="module")
def spec():
    return json.loads((ROOT / "artifacts/results/feature_spec.json").read_text())


@pytest.fixture(scope="module")
def ledger():
    return pd.read_parquet(ROOT / "artifacts/tables/feature_availability.parquet")


@pytest.fixture(scope="module")
def real_time(spec):
    return {f for f, cls in spec["AVAILABILITY_CLASS"].items() if cls == "real_time"}


@pytest.mark.parametrize("name,forbidden", [
    ("World Bank annual", WORLD_BANK_ANNUAL),
    ("finalised severity", FINALISED_SEVERITY),
    ("election", ELECTION),
])
def test_forbidden_blocks_are_absent_from_the_real_time_set(real_time, name, forbidden):
    leaked = sorted(real_time & forbidden)
    assert not leaked, f"{name} variables in the real-time set: {leaked}"


def test_partition_is_34_and_34(spec):
    classes = pd.Series(spec["AVAILABILITY_CLASS"])
    assert int((classes == "real_time").sum()) == 34
    assert int((classes == "ex_post").sum()) == 34


def test_every_real_time_feature_is_usable_at_or_before_the_origin(ledger, real_time):
    rt = ledger[ledger["feature"].isin(real_time)]
    assert len(rt) == len(real_time), "ledger must cover every real-time feature"
    late = rt[rt["usable_from_rule"] != "P0"]
    assert late.empty, (
        "real-time features usable only after the origin: "
        f"{late[['feature', 'usable_from_rule']].to_dict('records')}")


def test_ledger_and_spec_agree_on_every_feature(ledger, spec):
    from_ledger = dict(zip(ledger["feature"], ledger["info_set"]))
    assert from_ledger == spec["AVAILABILITY_CLASS"]


def test_ex_post_features_are_never_marked_usable_at_the_origin(ledger):
    ep = ledger[ledger["info_set"] == "ex_post"]
    assert (ep["usable_from_rule"] == "ex_post").all()


def test_ledger_covers_every_predictor_and_is_generated():
    """The ledger must be exported from the pipeline, not maintained by hand (RC-01)."""
    csv = ROOT / "artifacts/tables/availability_ledger_predictors.csv"
    assert csv.exists(), "run scripts/build_feature_availability.py"
    ledger = pd.read_csv(csv)
    assert len(ledger) == 68
    assert int((ledger["info_set"] == "real_time").sum()) == 34
    assert not (ROOT / "docs/revision7_availability_ledger.csv").exists(), (
        "the hand-written 7-row docs copy was replaced by the generated ledger")


@pytest.mark.skip(reason="RC-04: the 25-verifiable / 9-partly-verifiable split is a "
                         "per-feature VERIFICATION judgement about source release "
                         "dates. availability_ledger_predictors.csv now exists and "
                         "covers all 68 predictors, but carries no verification_status "
                         "column; that classification was made on branch "
                         "revision7-completion and cannot be derived from this "
                         "checkout without inventing it.")
def test_ledger_counts_are_25_verifiable_and_9_partly_verifiable():
    raise NotImplementedError
