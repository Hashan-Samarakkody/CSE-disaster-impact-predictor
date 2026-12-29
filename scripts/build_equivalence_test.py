"""Equivalence test: item 10 — real_time vs ex_post RMSE difference.

Tests whether the RMSE of real-time forecasts is practically equivalent to the RMSE of
ex-post forecasts (which have access to realised event characteristics). Equivalence is
declared if the bootstrap CI of (RMSE_real_time - RMSE_ex_post) falls entirely within
the pre-stated margin [-margin, +margin].

Pre-stated margins (declared before running, following the pre-registration protocol):
  - Y1 targets (return, horizons 5 and 10): margin = 0.10 log-return units
  - Y2 target (return, horizon 20): margin = 0.05 log-return units

Justification: 10% of the baseline naive_zero RMSE ≈ 0.28 for Y1, 0.06 for Y2;
margin set at 35% of this.

Method: paired bootstrap of (RMSE_real_time - RMSE_ex_post) per event (not per fold).
B = 10,000 bootstrap replications, resample events with replacement.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.verification import build_episode_ids
from src.utils.artifact_store import artifact_file, save_frame

RANDOM_STATE = 42
B = 10_000
EPISODE_GAP_DAYS = 14
CONFIRMATORY_MODELS = ("ridge", "random_forest", "mlp")
CONFIRMATORY_K = 10

# Pre-stated equivalence margins, in the units of the target's RMSE: Y1 is
# 100*ln(P5/P0), so percentage log-return units, NOT decimal log-return units.
MARGIN_Y1 = 0.10   # percentage log-return RMSE units, horizons 5 and 10
MARGIN_Y2 = 0.05   # log-ratio RMSE units, horizon 20

MARGIN_JUSTIFICATION = (
    "10% of baseline naive_zero RMSE ≈ 0.28 for Y1, 0.06 for Y2; "
    "margin set at 35% of this"
)


def bootstrap_rmse_diff(se_rt: np.ndarray, se_ep: np.ndarray,
                         rng: np.random.Generator, b: int = B,
                         clusters: np.ndarray | None = None
                         ) -> tuple[float, float, float]:
    """Paired bootstrap of RMSE_real_time - RMSE_ex_post, in the target's RMSE units.

    se_rt, se_ep: per-event squared errors for real_time and ex_post (aligned).
    clusters: episode id per event. Whole episodes are resampled with replacement,
        which is the dependence structure every other interval in the study uses.
        Passing None resamples individual events instead, which ignores the
        within-episode dependence and is reported only as a labelled sensitivity.

    Returns: (delta_rmse, ci_low, ci_high).
    """
    n = len(se_rt)
    delta_rmse = float(np.sqrt(np.mean(se_rt)) - np.sqrt(np.mean(se_ep)))

    if clusters is None:
        draw = lambda: rng.integers(0, n, size=n)
    else:
        members = [np.flatnonzero(clusters == c) for c in np.unique(clusters)]
        draw = lambda: np.concatenate(
            [members[k] for k in rng.integers(0, len(members), size=len(members))])

    boot = np.empty(b)
    for i in range(b):
        idx = draw()
        boot[i] = np.sqrt(np.mean(se_rt[idx])) - np.sqrt(np.mean(se_ep[idx]))
    return delta_rmse, float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> None:
    preds = pd.read_parquet(artifact_file("aspi_grid_predictions.parquet"))
    event_dates = pd.to_datetime(
        pd.read_parquet(artifact_file("dataset.parquet"))["event_date"])

    # Targets: (label, horizon, margin)
    targets = [
        ("Y1_5D",  5,  MARGIN_Y1),
        ("Y1_10D", 10, MARGIN_Y1),
        ("Y2",     20, MARGIN_Y2),
    ]

    rows = []
    for target_label, horizon, margin in targets:
        rt = preds[(preds.horizon == horizon) & (preds.info_set == "real_time") &
                   (preds.k == CONFIRMATORY_K) &
                   preds.model.isin(CONFIRMATORY_MODELS)].copy()
        ep = preds[(preds.horizon == horizon) & (preds.info_set == "ex_post") &
                   (preds.k == CONFIRMATORY_K) &
                   preds.model.isin(CONFIRMATORY_MODELS)].copy()

        if len(rt) == 0 or len(ep) == 0:
            print(f"  {target_label}: no data — skipping")
            continue

        # Merge on (model, fold, row) to get matched pairs
        rt = rt.set_index(["model", "fold", "row"])[["y_true", "y_pred"]].rename(
            columns={"y_pred": "y_pred_rt"})
        ep = ep.set_index(["model", "fold", "row"])[["y_pred"]].rename(
            columns={"y_pred": "y_pred_ep"})
        merged = rt.join(ep, how="inner").reset_index()

        if len(merged) == 0:
            print(f"  {target_label}: no matched pairs — skipping")
            continue

        # Per-event squared errors (aggregate across models: mean SE per row)
        merged["se_rt"] = (merged["y_pred_rt"] - merged["y_true"]) ** 2
        merged["se_ep"] = (merged["y_pred_ep"] - merged["y_true"]) ** 2

        # One value per (fold, row) pair: average over models for that event
        per_event = merged.groupby(["fold", "row"]).agg(
            se_rt=("se_rt", "mean"), se_ep=("se_ep", "mean")).reset_index()

        se_rt = per_event["se_rt"].to_numpy()
        se_ep = per_event["se_ep"].to_numpy()
        episodes = build_episode_ids(
            event_dates.to_numpy()[per_event["row"].to_numpy()], gap_days=EPISODE_GAP_DAYS)

        delta_rmse, ci_low, ci_high = bootstrap_rmse_diff(
            se_rt, se_ep, np.random.default_rng(RANDOM_STATE), clusters=episodes)
        # Dependence-ignoring sensitivity, reported beside the episode interval and
        # never in place of it.
        _, ci_low_ev, ci_high_ev = bootstrap_rmse_diff(
            se_rt, se_ep, np.random.default_rng(RANDOM_STATE), clusters=None)
        equivalence_supported = bool(ci_low >= -margin and ci_high <= margin)

        print(f"  {target_label} h={horizon}: delta_rmse={delta_rmse:+.4f} "
              f"episode CI=[{ci_low:+.4f}, {ci_high:+.4f}] "
              f"(event-level [{ci_low_ev:+.4f}, {ci_high_ev:+.4f}]) "
              f"margin={margin} equiv={equivalence_supported}")

        rows.append({
            "target": target_label,
            "horizon": horizon,
            "n_events": len(per_event),
            "n_episodes": int(len(np.unique(episodes))),
            "resampling_unit": "episode",
            "delta_rmse": delta_rmse,
            "ci_low": ci_low,
            "ci_high": ci_high,
            "ci_low_event_level_sensitivity": ci_low_ev,
            "ci_high_event_level_sensitivity": ci_high_ev,
            "equivalence_margin": margin,
            "margin_justification": MARGIN_JUSTIFICATION,
            "equivalence_supported": equivalence_supported,
        })

    out = pd.DataFrame(rows)
    save_frame(out, "equivalence_test",
               "Paired bootstrap of RMSE_real_time - RMSE_ex_post per event. "
               "Margins pre-stated: 0.10 for Y1 (horizons 5, 10), 0.05 for Y2 (horizon 20). "
               f"B={B} bootstrap replications, RANDOM_STATE={RANDOM_STATE}.")
    print(f"\nwrote equivalence_test.parquet ({len(out)} rows)")


if __name__ == "__main__":
    main()
