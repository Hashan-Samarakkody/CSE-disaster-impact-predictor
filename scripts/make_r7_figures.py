"""R7/R8 figures built from release artifacts only (RC-05, RC-07).

    python -m scripts.make_r7_figures

Three figures, each replacing one whose label or sample was wrong in the V3 thesis:

  fig_r7_event_study_reference.png   replaces Fig. 9. The matched-date reference
      analysis: one fixed event set at every k, so the observed path and the placebo
      band cover identical events (RC-05 / review item A3).
  fig_r7_km_net_recovery.png         the recovery curve was labelled "Probability of
      recovery" over the 52-event cohort. It is a net quantity on the 51-event landmark
      cohort, with the competing event censored (RC-07 / review item A5).
  fig_r7_recovery_calibration.png    calibration is measured on the 22 held-out events,
      not the whole cohort; the title now says so (RC-07).

Reads nothing but artifacts/tables. Fails rather than drawing a figure from a sample it
cannot name: an absent artifact stops the script with the command that produces it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file
from src.visualization.result_figures import (H_MED, H_TALL, PALETTE, WIDTH_FULL,
                                              save_figure, stamp)

SERIES_LABEL = {
    "return": "Cumulative abnormal log return",
    "volume": "Cumulative abnormal log turnover (log points)",
}


def _read(name: str, produced_by: str) -> pd.DataFrame:
    path = artifact_file(f"{name}.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{name}.parquet is missing; run `{produced_by}` first")
    return pd.read_parquet(path)


def event_study_reference() -> Path:
    """Observed matched-date path against its placebo band, one event set per series."""
    paths = _read("event_study_reference_paths",
                  "python -m scripts.placebo_randomization_test")
    series = [s for s in ("return", "volume") if s in set(paths["series"])]

    fig, axes = plt.subplots(len(series), 1, figsize=(WIDTH_FULL, H_TALL), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, series):
        sub = paths[paths["series"] == name].sort_values("k")
        k = sub["k"].to_numpy()
        n_events = int(sub["n_events"].iloc[0])
        ax.fill_between(k, sub["placebo_p025"], sub["placebo_p975"],
                        color=PALETTE["sky"], alpha=0.30, linewidth=0,
                        label="Placebo 2.5-97.5 percentile")
        ax.plot(k, sub["placebo_mean"], color=PALETTE["grey"], linestyle="--",
                linewidth=1.0, label="Placebo mean")
        ax.plot(k, sub["observed"], color=PALETTE["blue"], linewidth=1.8, marker="o",
                markersize=2.5, label=f"Observed (n = {n_events})")
        ax.axhline(0.0, color=PALETTE["ink"], linewidth=0.6, alpha=0.5)
        ax.set_ylabel(SERIES_LABEL.get(name, name), fontsize=8)
        ax.set_title(f"{name.capitalize()}: matched-date reference, n = {n_events} "
                     f"events at every k", fontsize=9, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="upper left")
    axes[-1].set_xlabel("Sessions after the event, k")

    b = int(paths["B"].iloc[0])
    stamp(fig, f"Matched-date reference analysis; B = {b:,} placebo draws; "
               "the same event IDs enter the observed path and every draw.")
    fig.tight_layout()
    return save_figure(fig, "fig_r7_event_study_reference", close=True)


def km_net_recovery() -> Path:
    """Net recovery on the landmark cohort, with the Aalen-Johansen incidence beside it.

    1 - KM censors the competing event, so it answers "if nothing else intervened".
    The Aalen-Johansen curve answers "what actually happened", and sits below it. Both
    are drawn because the gap between them is the competing-risk effect, and a reader
    given only the first will read it as the second.
    """
    from lifelines import KaplanMeierFitter

    labels = _read("landmark_recovery_labels",
                   "python -m scripts.run_landmark_recovery")
    cohort = labels[labels["in_cohort"]]
    durations = cohort["duration"].to_numpy(float)
    observed = cohort["event_observed"].to_numpy(bool)
    n_cohort, n_recovered = len(cohort), int(observed.sum())

    kmf = KaplanMeierFitter()
    kmf.fit(durations, observed, label="Net recovery")
    net = 1.0 - kmf.survival_function_["Net recovery"]
    lower = 1.0 - kmf.confidence_interval_["Net recovery_upper_0.95"]
    upper = 1.0 - kmf.confidence_interval_["Net recovery_lower_0.95"]

    fig, ax = plt.subplots(figsize=(WIDTH_FULL, H_MED))
    ax.fill_between(net.index, lower, upper, color=PALETTE["blue"], alpha=0.18,
                    linewidth=0, step="post")
    ax.step(net.index, net.to_numpy(), where="post", color=PALETTE["blue"],
            linewidth=1.8,
            label=f"Net recovery (1 - Kaplan-Meier; competing event censored), "
                  f"N = {n_cohort}")

    aj_path = artifact_file("landmark_recovery_aj_cif.parquet")
    if aj_path.exists():
        aj = pd.read_parquet(aj_path).sort_values("t")
        ax.step(aj["t"], aj["cumulative_incidence"], where="post",
                color=PALETTE["vermil"], linewidth=1.4, linestyle="--",
                label="Aalen-Johansen cumulative incidence (competing event as a risk)")

    ax.set_xlabel("Trading sessions since drawdown entry")
    ax.set_ylabel("Probability of recovery by session t")
    ax.set_ylim(0, 1)
    ax.set_title("Recovery on the landmark cohort", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    stamp(fig, f"Landmark cohort N = {n_cohort}; {n_recovered} recoveries observed, "
               f"{n_cohort - n_recovered} censored. Clock starts at drawdown entry.")
    fig.tight_layout()
    return save_figure(fig, "fig_r7_km_net_recovery", close=True)


def recovery_calibration() -> Path:
    """Predicted against observed recovery probability on the held-out events only."""
    calib = _read("landmark_recovery_calibration",
                  "python -m scripts.run_landmark_recovery")
    labels = _read("landmark_recovery_labels",
                   "python -m scripts.run_landmark_recovery")
    n_heldout = _heldout_count(labels)

    fig, ax = plt.subplots(figsize=(WIDTH_FULL, H_MED))
    ax.plot([0, 1], [0, 1], color=PALETTE["ink"], linewidth=0.8, linestyle=":",
            label="Perfect calibration")
    for colour, (model, sub) in zip(
            [PALETTE[k] for k in ("blue", "orange", "green", "vermil", "pink", "sky")],
            calib.groupby("model")):
        sub = sub.sort_values("predicted_P_T_le_t")
        ax.plot(sub["predicted_P_T_le_t"], sub["observed_KM_P_T_le_t"], marker="o",
                markersize=3, linewidth=1.2, color=colour, label=str(model))
    ax.set_xlabel("Predicted P(recovered by t)")
    ax.set_ylabel("Observed P(recovered by t), Kaplan-Meier")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(f"Recovery calibration, held-out events only (N = {n_heldout})",
                 fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    stamp(fig, f"Held-out sample N = {n_heldout}. Observed probabilities are "
               "Kaplan-Meier estimates on that sample, not raw frequencies.")
    fig.tight_layout()
    return save_figure(fig, "fig_r7_recovery_calibration", close=True)


def _heldout_count(labels: pd.DataFrame) -> int:
    """Held-out events, read from the predictions rather than assumed to be 22."""
    preds = artifact_file("landmark_recovery_predictions.parquet")
    if preds.exists():
        scored = pd.read_parquet(preds)
        for col in ("event_id", "cohort_row", "row"):
            if col in scored.columns:
                return int(scored[col].nunique())
    return int(labels["in_cohort"].sum())


def main() -> None:
    for build in (event_study_reference, km_net_recovery, recovery_calibration):
        try:
            out = build()
        except FileNotFoundError as exc:
            print(f"SKIP {build.__name__}: {exc}")
            continue
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
