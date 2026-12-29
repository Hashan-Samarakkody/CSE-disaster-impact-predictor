"""Population summary (RC-10 / reviewer B2): which events are in which sample.

The study quotes seven populations — 74, 66, 61, 40 (38 episodes), 34, 51 and 22. Two
of them are 61-event sets that are NOT assumed equal merely because they share a count;
this script records each set by event id and checks the pairs explicitly.

Writes population_summary.parquet (one row per population) and
population_overlap.parquet (one row per ordered pair).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.event_study import build_abnormal_panel
from src.evaluation.verification import build_episode_ids
from src.training.walk_forward import generate_walk_forward_splits
from src.utils.artifact_store import artifact_file, save_frame

TRAIN_WINDOW, TEST_WINDOW, STEP = 30, 10, 10
EPISODE_GAP_DAYS = 14

# Counts the manuscript quotes, so a drift is reported rather than discovered later.
EXPECTED = {
    "modelled_events": 74,
    "turnover_event_study": 66,
    "turnover_labelled": 61,
    "return_heldout": 40,
    "turnover_heldout": 34,
    "recovery_cohort": 51,
    "recovery_heldout": 22,
}


def main() -> None:
    data = pd.read_parquet(artifact_file("dataset.parquet")).reset_index(drop=True)
    data["event_id"] = np.arange(len(data))
    event_dates = pd.to_datetime(data["event_date"])

    splits = list(generate_walk_forward_splits(len(data), TRAIN_WINDOW, TEST_WINDOW, STEP))
    heldout = np.concatenate([s.test_index for s in splits])

    from scripts.run_event_study import load_daily
    panel = build_abnormal_panel(load_daily(), event_dates,
                                 model="mean", value_col="log_volume")
    turnover_event_study = np.asarray(panel.event_ids)

    turnover_labelled = data.index[
        data["Y2_5D_Forward_AbnormalVolume_LogRatio"].notna()].to_numpy()
    recovery_cohort = data.index[data["Y3_drawdown_occurred"]].to_numpy()

    populations = {
        "modelled_events": data["event_id"].to_numpy(),
        "turnover_event_study": turnover_event_study,
        "turnover_labelled": turnover_labelled,
        "return_heldout": heldout,
        "turnover_heldout": np.intersect1d(heldout, turnover_labelled),
        "recovery_cohort": recovery_cohort,
        "recovery_heldout": np.intersect1d(heldout, recovery_cohort),
    }

    rows = []
    for name, ids in populations.items():
        ids = np.unique(np.asarray(ids, dtype=int))
        episodes = build_episode_ids(event_dates.to_numpy()[ids],
                                     gap_days=EPISODE_GAP_DAYS) if len(ids) else []
        expected = EXPECTED.get(name)
        rows.append({
            "population": name,
            "n_events": len(ids),
            "n_episodes": int(len(np.unique(episodes))) if len(ids) else 0,
            "expected_n": expected,
            "matches_manuscript": None if expected is None else bool(len(ids) == expected),
            "first_event_date": str(event_dates.iloc[ids[0]].date()) if len(ids) else "",
            "last_event_date": str(event_dates.iloc[ids[-1]].date()) if len(ids) else "",
            "event_ids": ",".join(map(str, ids)),
        })
    summary = pd.DataFrame(rows)

    pairs = []
    names = list(populations)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            sa = set(np.asarray(populations[a], dtype=int).tolist())
            sb = set(np.asarray(populations[b], dtype=int).tolist())
            pairs.append({
                "a": a, "b": b, "n_a": len(sa), "n_b": len(sb),
                "n_shared": len(sa & sb),
                "same_count": len(sa) == len(sb),
                "identical_set": sa == sb,
                "only_in_a": ",".join(map(str, sorted(sa - sb))),
                "only_in_b": ",".join(map(str, sorted(sb - sa))),
            })
    overlap = pd.DataFrame(pairs)

    save_frame(summary, "population_summary",
               "Event-id set and count for every population the study quotes, with the "
               "manuscript's expected count. RC-10 / reviewer B2.")
    save_frame(overlap, "population_overlap",
               "Pairwise set comparison between populations. same_count without "
               "identical_set is the case reviewer B2 warns about.")

    print(summary[["population", "n_events", "n_episodes", "expected_n",
                   "matches_manuscript"]].to_string(index=False))
    drift = summary[summary["matches_manuscript"] == False]  # noqa: E712
    if len(drift):
        print("\nCounts differing from the manuscript:")
        for _, r in drift.iterrows():
            print(f"  {r['population']}: {r['n_events']} here, "
                  f"{r['expected_n']} in the manuscript")

    same_count_different_set = overlap[overlap["same_count"] & ~overlap["identical_set"]]
    if len(same_count_different_set):
        print("\nSame count but different events (do not conflate):")
        for _, r in same_count_different_set.iterrows():
            print(f"  {r['a']} vs {r['b']}: {r['n_a']} each, {r['n_shared']} shared")


if __name__ == "__main__":
    main()
