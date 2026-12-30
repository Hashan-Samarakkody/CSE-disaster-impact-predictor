"""Landmark recovery labels: the clock starts at drawdown entry, not at onset.

Implements the estimand stated in the dissertation, Chapter 4.2-4.3 and Equation 3:

    d  = min{ j in 1..5 : P_j < P0 }            drawdown entry
    Y3 = min{ k > d : P_k >= P0 } - d           sessions from entry to recovery

Follow-up ends at d + 90, at the data end, or at the onset of the next qualifying
disaster, whichever comes first; the next disaster is a competing event, so the
estimand is the cause-specific hazard of recovery before another disaster.

Two states are outside the cohort and are NOT censored observations:
  no_drawdown            the index never closes below P0 within the first five sessions
  competing_before_entry the next qualifying disaster begins on or before d, so no part
                         of the recovery could be attributed to this event

Tie rules, stated because they are not implied by the formula:
  * an equal close counts as recovery (P_k >= P0, not strictly greater)
  * a competing onset in the same session as a recovery takes priority
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DRAWDOWN_WINDOW = 5
MAX_RECOVERY_SESSIONS = 90

IN_COHORT = ("recovered", "next_disaster", "administrative_cap", "data_end")
OUTSIDE_COHORT = ("no_drawdown", "competing_before_entry", "no_baseline")


def landmark_label(closes, baseline, next_session=None,
                   gate: int = DRAWDOWN_WINDOW, cap: int = MAX_RECOVERY_SESSIONS) -> dict:
    """Label one event. `closes` is P_1, P_2, ... from the prediction origin.

    `next_session` is the 1-based session index of the next qualifying disaster, or
    None. Returns a dict whose `state` is one of IN_COHORT or OUTSIDE_COHORT; duration
    and event_observed are NaN/False for states outside the cohort.
    """
    p = np.asarray(closes, dtype=float)
    out = {"state": None, "drawdown_session": np.nan, "duration": np.nan,
           "event_observed": False, "recovery_session": np.nan, "follow_up_end": np.nan}

    if not np.isfinite(baseline) or baseline <= 0 or len(p) == 0:
        out["state"] = "no_baseline"
        return out

    gate_slice = p[:gate]
    hit = np.flatnonzero(np.isfinite(gate_slice) & (gate_slice < baseline))
    if not len(hit):
        out["state"] = "no_drawdown"
        return out

    d = int(hit[0] + 1)                      # 1-based session index of drawdown entry
    out["drawdown_session"] = d
    competing = int(next_session) if next_session is not None else None

    if competing is not None and competing <= d:
        out["state"] = "competing_before_entry"
        return out

    # Recovery is searched strictly after d; an equal close counts as recovery.
    horizon = min(d + cap, len(p))
    after = p[d:horizon]
    rec = np.flatnonzero(np.isfinite(after) & (after >= baseline))
    r = int(d + 1 + rec[0]) if len(rec) else None

    # A competing onset in the same session as the recovery takes priority.
    if r is not None and (competing is None or r < competing):
        out.update(state="recovered", duration=float(r - d), event_observed=True,
                   recovery_session=r, follow_up_end=r)
        return out

    if competing is not None and competing <= horizon:
        stop, state = competing, "next_disaster"
    elif len(p) >= d + cap:
        stop, state = d + cap, "administrative_cap"
    else:
        stop, state = len(p), "data_end"

    out.update(state=state, duration=float(stop - d), event_observed=False,
               follow_up_end=stop)
    return out


def build_landmark_labels(market: pd.DataFrame, event_dates, date_col="date",
                          price_col="aspi_close") -> pd.DataFrame:
    """One row per event, in the order given. `event_dates` must be sorted ascending."""
    market = market.sort_values(date_col).reset_index(drop=True)
    dates = pd.to_datetime(market[date_col])
    date_values = dates.to_numpy()
    closes = market[price_col].to_numpy(dtype=float)
    events = [pd.Timestamp(e) for e in pd.to_datetime(pd.Series(list(event_dates)))]

    rows = []
    for i, ev in enumerate(events):
        after = np.flatnonzero(date_values >= np.datetime64(ev))
        position = int(after[0]) if len(after) else None
        if position is None or position == 0:
            rows.append({"event_id": i, "event_date": ev, "state": "no_baseline",
                         "drawdown_session": np.nan, "duration": np.nan,
                         "event_observed": False, "in_cohort": False})
            continue

        baseline = closes[position - 1]
        next_session = None
        if i + 1 < len(events):
            nxt = np.flatnonzero(date_values >= np.datetime64(events[i + 1]))
            if len(nxt):
                next_session = max(0, int(nxt[0]) - position + 1)

        label = landmark_label(closes[position:], baseline, next_session)
        # Calendar date on which the label resolves, for the walk-forward purge.
        end = label["follow_up_end"]
        label_end = (date_values[min(position + int(end) - 1, len(date_values) - 1)]
                     if np.isfinite(end) else np.datetime64("NaT"))
        rows.append({"event_id": i, "event_date": ev, **label,
                     "label_end_date": label_end,
                     "in_cohort": label["state"] in IN_COHORT})
    return pd.DataFrame(rows)
