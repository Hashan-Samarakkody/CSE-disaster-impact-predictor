"""Does the 52-event cohort differ from the thesis's 51 by the rule Chapter 4.3 states?

Chapter 4.3: "an event whose next qualifying disaster begins on or before its own
drawdown entry is left out of the cohort, because no part of its recovery could be
attributed to it." The R7-T5 implementation in this checkout does not apply that rule.

This script recomputes the drawdown-entry session d and the competing-event session
t_next for every event, identifies the events the rule would exclude, and reports the
held-out survival metrics with and without them. The models are NOT refitted, so the
comparison measures the effect on the scored sample, not on the fitted models.

Read-only: writes no artifact.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.survival_metrics import harrell_c_index, integrated_brier_score
from src.targets.event_targets import (DRAWDOWN_WINDOW, _session,
                                       find_competing_event_position,
                                       find_event_session)
from src.utils.artifact_store import artifact_file


def drawdown_entry(market, position, b, price_col="aspi_close"):
    """First of the first DRAWDOWN_WINDOW sessions to close below b, else None."""
    gate_end = _session(market, position, DRAWDOWN_WINDOW)
    if gate_end is None:
        gate_end = len(market) - 1
    closes = market.iloc[position:gate_end + 1][price_col].to_numpy(float)
    hit = np.flatnonzero(closes < b)
    return int(hit[0] + 1) if len(hit) else None


def main() -> None:
    data = pd.read_parquet(artifact_file("dataset.parquet")).reset_index(drop=True)
    market = pd.read_parquet(artifact_file("market_feats.parquet"))
    market = market.sort_values("date").reset_index(drop=True)
    market["date"] = pd.to_datetime(market["date"])

    event_dates = pd.to_datetime(data["event_date"]).tolist()
    rows = []
    for i, ev in enumerate(event_dates):
        position = find_event_session(market, ev)
        if position is None:
            continue
        p0 = float(market.iloc[position - 1]["aspi_close"])
        d = drawdown_entry(market, position, p0)
        competing = find_competing_event_position(market, event_dates, i)
        t_next = None if competing is None else max(0, competing - position + 1)
        rows.append({"event_id": i, "event_date": ev.date(), "drawdown_session": d,
                     "t_next": t_next,
                     "in_cohort_here": bool(data.loc[i, "Y3_drawdown_occurred"]),
                     "competing_before_entry": bool(
                         d is not None and t_next is not None and t_next <= d)})
    flags = pd.DataFrame(rows)

    excluded = flags[flags["in_cohort_here"] & flags["competing_before_entry"]]
    print(f"cohort here: {int(flags['in_cohort_here'].sum())} events")
    print(f"excluded by the Chapter 4.3 rule: {len(excluded)}")
    if len(excluded):
        print(excluded[["event_id", "event_date", "drawdown_session", "t_next"]]
              .to_string(index=False))
    print(f"cohort under the thesis rule: "
          f"{int(flags['in_cohort_here'].sum()) - len(excluded)}")

    oof = pd.read_parquet(artifact_file("landmark_recovery_predictions.parquet"))
    drop = set(excluded["event_id"].tolist())
    if not drop:
        return

    print("\nHeld-out metrics, models NOT refitted (scored-sample effect only):")
    print(f"{'model':<34} {'C(52)':>7} {'C(51)':>7} {'dC':>7} "
          f"{'IBS(52)':>8} {'IBS(51)':>8} {'dIBS':>8}")
    times = np.array([10.0, 20.0, 30.0, 60.0, 90.0])
    surv_cols = [f"P_T_le_{int(t)}" for t in times]
    for name, g in oof.groupby("model", sort=False):
        keep = ~g["row"].isin(drop)
        out = []
        for subset in (g, g[keep]):
            d_ = subset["duration"].to_numpy(float)
            e_ = subset["event_observed"].to_numpy(bool)
            p_ = subset["pred_median"].to_numpy(float)
            S = 1.0 - subset[surv_cols].to_numpy(float)
            ibs = integrated_brier_score(d_, e_, S, times=times,
                                         train_durations=d_, train_event_observed=e_,
                                         allow_missing_weights=True)
            out.append((harrell_c_index(d_, e_, p_), ibs["integrated_brier_score"]))
        (c52, i52), (c51, i51) = out
        print(f"{name:<34} {c52:7.4f} {c51:7.4f} {c51 - c52:+7.4f} "
              f"{i52:8.4f} {i51:8.4f} {i51 - i52:+8.4f}")
    print(f"\nheld-out n: {g['row'].nunique()} -> {g[keep]['row'].nunique()}")


if __name__ == "__main__":
    main()
