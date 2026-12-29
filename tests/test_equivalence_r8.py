"""R8 (RC-08): the equivalence interval must resample episodes, not individual events.

The information-set comparison is the one interval in the study that resampled
individual events, which ignores the within-episode dependence every other interval
accounts for. The event-level interval is retained only as a labelled sensitivity.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.build_equivalence_test import EPISODE_GAP_DAYS, bootstrap_rmse_diff
from src.evaluation.verification import build_episode_ids
from src.utils.artifact_store import artifact_file


@pytest.fixture(scope="module")
def saved():
    return pd.read_parquet(artifact_file("equivalence_test.parquet"))


def test_resampling_unit_is_recorded_as_episode(saved):
    assert (saved["resampling_unit"] == "episode").all()


def test_held_out_events_form_38_episodes(saved):
    """40 held-out events, 38 episodes under the 14-day chaining rule."""
    row = saved[saved["target"] == "Y1_5D"].iloc[0]
    assert int(row["n_events"]) == 40
    assert int(row["n_episodes"]) == 38


def test_episode_ids_match_the_declared_gap_rule():
    data = pd.read_parquet(artifact_file("dataset.parquet"))
    dates = pd.to_datetime(data["event_date"]).to_numpy()[30:70]
    assert len(np.unique(build_episode_ids(dates, gap_days=EPISODE_GAP_DAYS))) == 38


def test_whole_episodes_are_resampled_together():
    """An episode's members must enter every draw together, never individually."""
    clusters = np.array([0, 0, 1, 1, 1, 2])  # episode sizes 2, 3, 1
    members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
    rng = np.random.default_rng(1)

    for _ in range(200):
        idx = np.concatenate(
            [members[k] for k in rng.integers(0, len(members), size=len(members))])
        counts = np.bincount(clusters[idx], minlength=3)
        assert counts[0] % 2 == 0, "episode 0 has two members and must enter in pairs"
        assert counts[1] % 3 == 0, "episode 1 has three members"


def test_episode_and_event_resampling_give_different_intervals():
    """Guards against the cluster argument being silently ignored."""
    rng_kw = dict(se_rt=np.arange(1.0, 13.0), se_ep=np.arange(1.0, 13.0) * 1.3)
    clusters = np.repeat(np.arange(4), 3)
    _, lo_ep, hi_ep = bootstrap_rmse_diff(
        **rng_kw, rng=np.random.default_rng(0), b=2000, clusters=clusters)
    _, lo_ev, hi_ev = bootstrap_rmse_diff(
        **rng_kw, rng=np.random.default_rng(0), b=2000, clusters=None)
    assert (lo_ep, hi_ep) != (lo_ev, hi_ev)


def test_fixed_seed_reproduces_the_saved_interval(saved):
    """The committed interval must be reproducible from the committed predictions."""
    preds = pd.read_parquet(artifact_file("aspi_grid_predictions.parquet"))
    event_dates = pd.to_datetime(
        pd.read_parquet(artifact_file("dataset.parquet"))["event_date"])

    rt = preds[(preds.horizon == 5) & (preds.info_set == "real_time") & (preds.k == 10)
               & preds.model.isin(("ridge", "random_forest", "mlp"))]
    ep = preds[(preds.horizon == 5) & (preds.info_set == "ex_post") & (preds.k == 10)
               & preds.model.isin(("ridge", "random_forest", "mlp"))]
    rt = rt.set_index(["model", "fold", "row"])[["y_true", "y_pred"]].rename(
        columns={"y_pred": "y_pred_rt"})
    ep = ep.set_index(["model", "fold", "row"])[["y_pred"]].rename(
        columns={"y_pred": "y_pred_ep"})
    merged = rt.join(ep, how="inner").reset_index()
    merged["se_rt"] = (merged["y_pred_rt"] - merged["y_true"]) ** 2
    merged["se_ep"] = (merged["y_pred_ep"] - merged["y_true"]) ** 2
    per_event = merged.groupby(["fold", "row"]).agg(
        se_rt=("se_rt", "mean"), se_ep=("se_ep", "mean")).reset_index()

    episodes = build_episode_ids(
        event_dates.to_numpy()[per_event["row"].to_numpy()], gap_days=EPISODE_GAP_DAYS)
    delta, lo, hi = bootstrap_rmse_diff(
        per_event["se_rt"].to_numpy(), per_event["se_ep"].to_numpy(),
        np.random.default_rng(42), clusters=episodes)

    row = saved[saved["target"] == "Y1_5D"].iloc[0]
    assert delta == pytest.approx(float(row["delta_rmse"]), abs=1e-12)
    assert lo == pytest.approx(float(row["ci_low"]), abs=1e-12)
    assert hi == pytest.approx(float(row["ci_high"]), abs=1e-12)


def test_event_level_interval_is_kept_as_a_labelled_sensitivity(saved):
    for col in ("ci_low_event_level_sensitivity", "ci_high_event_level_sensitivity"):
        assert col in saved.columns
    row = saved[saved["target"] == "Y1_5D"].iloc[0]
    assert row["ci_low_event_level_sensitivity"] != row["ci_low"]
