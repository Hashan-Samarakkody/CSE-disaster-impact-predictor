"""SCSE 2027 paper figures, from release artifacts only (RP-02).

    python -m scripts.make_paper_figures

Reads nothing but artifacts/tables and artifacts/results. Two figures:

  fig_paper_01_event_time.png   returns (n = 74) and turnover. The turnover panel draws
      the matched-date reference path (n = 61) solid with its placebo band, and the
      66-event descriptive path dashed and labelled as descriptive. They are different
      samples, so they are different lines, never averaged into one.
  fig_paper_04_net_recovery.png  net recovery on the landmark cohort, N = 51, with
      numbers at risk and the Aalen-Johansen incidence beside it.

Font policy (review item C2): the paper is typeset in Times New Roman, and a figure in a
different face is visible on the page. If Times New Roman is not installed this script
stops rather than falling back. LibreOffice silently substitutes Liberation Serif, which
is how the submitted PDF ended up in the wrong face; a silent fallback here would repeat
that mistake in the figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file

FIGURE_DIR = ROOT / "docs" / "figures"
REQUIRED_FONT = "Times New Roman"
DPI = 600  # IEEE wants 600 dpi for line art

INK = "#000000"
ACCENT = "#0072B2"
SECOND = "#D55E00"
BAND = "#56B4E9"
GREY = "#666666"


def require_times_new_roman() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    if REQUIRED_FONT not in available:
        sys.exit(
            f"{REQUIRED_FONT} is not installed. The paper is typeset in it, and a "
            "figure in another face is visible on the page.\n"
            "Install it, or build the figures on a machine that has it. This script "
            "will not fall back: LibreOffice substituting Liberation Serif is how the "
            "submitted PDF ended up in the wrong face."
        )
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": [REQUIRED_FONT],
        "mathtext.fontset": "stix",
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.6,
        "savefig.bbox": "tight",
    })


def _read(name: str, produced_by: str) -> pd.DataFrame:
    path = artifact_file(f"{name}.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{name}.parquet is missing; run `{produced_by}` first")
    return pd.read_parquet(path)


def _save(fig, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / f"{name}.png"
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def figure_one_event_time() -> Path:
    """Cumulative abnormal return and turnover in event time."""
    caar = _read("event_study_caar", "python -m scripts.run_event_study")
    ref = _read("event_study_reference_paths",
                "python -m scripts.placebo_randomization_test")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))

    ret = caar[caar["series"] == "return"].sort_values("event_time")
    n_ret = int(ret["n_events"].iloc[0])
    axes[0].fill_between(ret["event_time"], ret["ci_low"], ret["ci_high"],
                         color=BAND, alpha=0.25, linewidth=0, label="95% CI")
    axes[0].plot(ret["event_time"], ret["caar"], color=ACCENT, linewidth=1.4,
                 label=f"CAAR (n = {n_ret})")
    axes[0].set_ylabel("cumulative abnormal log return")
    axes[0].set_title("(a) Return", loc="left")

    vol_ref = ref[ref["series"] == "volume"].sort_values("k")
    n_ref = int(vol_ref["n_events"].iloc[0])
    axes[1].fill_between(vol_ref["k"], vol_ref["placebo_p025"], vol_ref["placebo_p975"],
                         color=BAND, alpha=0.25, linewidth=0,
                         label="placebo 2.5-97.5 pct")
    axes[1].plot(vol_ref["k"], vol_ref["observed"], color=ACCENT, linewidth=1.4,
                 label=f"matched reference (n = {n_ref})")

    vol_desc = caar[caar["series"] == "volume"].sort_values("event_time")
    if len(vol_desc):
        n_desc = int(vol_desc["n_events"].iloc[0])
        # Dashed and named descriptive: a different sample from the reference line, so
        # the reader must not read the two as one series measured twice.
        axes[1].plot(vol_desc["event_time"], vol_desc["caar"], color=SECOND,
                     linewidth=1.1, linestyle="--",
                     label=f"descriptive (n = {n_desc})")
    axes[1].set_ylabel("cumulative abnormal log turnover (log points)")
    axes[1].set_title("(b) Turnover", loc="left")

    for ax in axes:
        ax.axhline(0.0, color=INK, linewidth=0.5, alpha=0.6)
        ax.set_xlabel("sessions after the event, $k$")
        ax.legend(frameon=False, loc="upper left")
        ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    return _save(fig, "fig_paper_01_event_time")


def figure_four_net_recovery() -> Path:
    """Net recovery with numbers at risk, and the competing-risk incidence beside it."""
    from lifelines import KaplanMeierFitter

    labels = _read("landmark_recovery_labels",
                   "python -m scripts.run_landmark_recovery")
    cohort = labels[labels["in_cohort"]]
    durations = cohort["duration"].to_numpy(float)
    observed = cohort["event_observed"].to_numpy(bool)
    n_cohort = len(cohort)

    kmf = KaplanMeierFitter().fit(durations, observed, label="net")
    net = 1.0 - kmf.survival_function_["net"]

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.step(net.index, net.to_numpy(), where="post", color=ACCENT, linewidth=1.4,
            label=f"net recovery (1 - KM), N = {n_cohort}")

    aj_path = artifact_file("landmark_recovery_aj_cif.parquet")
    if aj_path.exists():
        aj = pd.read_parquet(aj_path).sort_values("t")
        ax.step(aj["t"], aj["cumulative_incidence"], where="post", color=SECOND,
                linewidth=1.1, linestyle="--", label="Aalen-Johansen incidence")

    ax.set_xlabel("trading sessions since drawdown entry")
    ax.set_ylabel("probability of recovery by $t$")
    ax.set_ylim(0, 1)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    # Numbers at risk, which is what makes the flat right-hand tail readable rather
    # than impressive: by session 60 almost nobody is still being observed.
    ticks = [t for t in (0, 10, 20, 30, 60, 90) if t <= float(np.nanmax(durations))]
    at_risk = [int(np.sum(durations >= t)) for t in ticks]
    ax.set_xticks(ticks)
    label = "  ".join(f"{t}:{n}" for t, n in zip(ticks, at_risk))
    fig.text(0.5, -0.06, f"at risk   {label}", ha="center", fontsize=6.5, color=GREY)

    fig.tight_layout()
    return _save(fig, "fig_paper_04_net_recovery")


def main() -> None:
    require_times_new_roman()
    for build in (figure_one_event_time, figure_four_net_recovery):
        try:
            out = build()
        except FileNotFoundError as exc:
            print(f"SKIP {build.__name__}: {exc}")
            continue
        print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
