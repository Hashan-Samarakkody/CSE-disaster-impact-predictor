"""RC-09: Y2 is now ledger-backed, and the 18 published deltas must follow from it.

The ledger is meant to be the one authoritative per-event export. Until now Y2 lived
only in verdict_table.parquet, so its numbers could be quoted but not checked. These
tests are what make the closure real: if the ledger's Y2 rows ever stop reproducing the
published deltas, something moved that nobody meant to move.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file

Y2 = "Y2_5D_Forward_AbnormalVolume_LogRatio"


def _rmse(a, b) -> float:
    return float(np.sqrt(np.mean((np.asarray(a, float) - np.asarray(b, float)) ** 2)))


@pytest.fixture(scope="module")
def ledger() -> pd.DataFrame:
    path = artifact_file("prediction_ledger.parquet")
    if not path.exists():
        pytest.skip("run `python -m scripts.build_prediction_ledger` first")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def y2(ledger) -> pd.DataFrame:
    rows = ledger[ledger["target"] == Y2]
    if rows.empty:
        pytest.skip("ledger has no Y2 rows; run tools/extract_legacy_predictions.py")
    return rows


@pytest.fixture(scope="module")
def verdicts() -> pd.DataFrame:
    return pd.read_parquet(artifact_file("verdict_table.parquet")).query("target == @Y2")


def test_y2_is_in_the_ledger(y2):
    assert y2["model"].nunique() == 11, sorted(y2["model"].unique())
    assert y2["fold"].nunique() == 4


def test_every_y2_truth_matches_the_dataset(y2):
    """The fold-position to event-row mapping is the fragile part; this pins it."""
    dataset = pd.read_parquet(artifact_file("dataset.parquet"))
    truth = dataset[Y2]
    wrong = [int(r.event_id) for r in y2.itertuples()
             if not np.isclose(r.y_true, truth.iloc[int(r.event_id)], rtol=0, atol=1e-9)]
    assert not wrong, f"stored truth disagrees with the dataset at rows {sorted(set(wrong))[:5]}"


def test_the_eighteen_published_deltas_reproduce(y2, verdicts):
    assert len(verdicts) == 18, len(verdicts)
    worst, mismatches = 0.0, []
    for row in verdicts.itertuples():
        model = y2[y2["model"] == row.model].set_index("event_id").sort_index()
        bench = y2[y2["model"] == row.baseline].set_index("event_id").sort_index()
        assert not model.empty and not bench.empty, f"{row.model} / {row.baseline}"
        common = model.index.intersection(bench.index)
        model, bench = model.loc[common], bench.loc[common]
        delta = _rmse(model["y_true"], bench["y_pred"]) - _rmse(model["y_true"], model["y_pred"])
        diff = abs(delta - float(row.delta_rmse))
        worst = max(worst, diff)
        if diff > 1e-9:
            mismatches.append(f"{row.model} vs {row.baseline}: {delta:+.6f} "
                              f"vs {row.delta_rmse:+.6f}")
    assert not mismatches, mismatches
    assert worst == 0.0, f"max |diff| {worst:.3e}"


def test_stacked_is_a_strict_subset_not_a_different_sample(y2):
    """stacked has no fold-0 predictions. It may score fewer events, never other ones."""
    stacked = set(y2.loc[y2["model"] == "stacked", "event_id"])
    others = set(y2.loc[y2["model"] == "ridge", "event_id"])
    assert stacked < others, "stacked must score a subset of the full Y2 event set"
    assert len(stacked) == 24 and len(others) == 34


def test_benchmarks_cover_every_event_their_model_scores(y2):
    """Partial benchmark coverage is what silently unpairs a comparison."""
    for baseline in ("naive_zero", "naive_train_mean"):
        bench = set(y2.loc[y2["model"] == baseline, "event_id"])
        for model in y2["model"].unique():
            if model in ("naive_zero", "naive_train_mean"):
                continue
            scored = set(y2.loc[y2["model"] == model, "event_id"])
            assert scored <= bench, (
                f"{baseline} misses {len(scored - bench)} event(s) that {model} scores")


def test_no_pipeline_stage_reads_a_pickle(ledger):
    """R7. The extraction was a one-off outside the pipeline; the pipeline stays clean."""
    stages = re.findall(
        r'"([\w_]+)"',
        re.search(r"STAGES = \[(.*?)\]",
                  (ROOT / "scripts" / "run_all.py").read_text(encoding="utf-8"),
                  re.S).group(1))
    offenders = []
    for stage in stages:
        path = ROOT / "scripts" / f"{stage}.py"
        if not path.exists():
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        for call in ("pickle.load", "read_pickle", "joblib.load"):
            if call in source:
                offenders.append((stage, call))
    assert not offenders, f"pipeline stage reads a pickle: {offenders}"
