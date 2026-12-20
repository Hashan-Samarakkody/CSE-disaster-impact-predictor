"""Randomization inference for the event-study CAAR / CAAV.

The Kolari-Pynnonen (2010) cross-event correlation correction is uninformative in a
single-index design because every estimation window draws residuals from the same ASPI
series, giving mean pairwise correlation ≈ 0.998 (returns) / 1.000 (volume).  This
script provides a correct alternative: a pure randomization p-value for the cumulative
average abnormal return and volume at each of the declared horizons.

Procedure
---------
For each of B = 5 000 replications:
  1.  For every real disaster event (n = 74 for returns, 66 for volume), draw one
      placebo origin uniformly at random from that event's pool.  Each pool contains
      trading sessions satisfying:
        * same calendar month (1-12) as the real event;
        * different calendar year;
        * event window [-5, +20] around every real event excluded from candidates;
        * pre-event 20-session realised volatility within VOL_RATIO of the real
          event's (keeps only plausible market conditions).
      Pool fallback order (logged and counted):
        (a) if vol filter leaves fewer than 10 candidates: relax vol constraint;
        (b) if no same-month different-year candidates: relax year constraint;
        (c) last resort: any unblocked session.
      --strict disables all fallbacks and raises if any pool would be empty.
  2.  Compute the CAAR (returns, market model, 74 events) and CAAV (log-volume,
      mean-adjusted, 66 events with valid log_volume) for horizons 1, 5, 10, 20.

The two-sided rank-based randomization p-value is
      p = rank(|CAAR_observed| in {|CAAR_b|, |CAAR_observed|}) / (1 + B)
        = (1 + #{|CAAR_b| ≥ |CAAR_observed|}) / (1 + B)

MIN_ESTIMATION_ROWS matches the main event study (src.targets.abnormal_returns).

Outputs
-------
  artifacts/tables/event_study_randomization.parquet
      One row per (series, horizon) with observed, placebo mean/SD, p_rand, CI95.
  artifacts/tables/event_study_randomization.provenance.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import argparse

from src.evaluation.event_study import EVENT_WINDOW, build_abnormal_panel
from src.targets.abnormal_returns import (ESTIMATION_WINDOW, MIN_ESTIMATION_ROWS,
                                           align_market_factor)
from src.utils.artifact_store import artifact_file, save_frame

RANDOM_STATE = 42
B = 5_000
HORIZONS = (1, 5, 10, 20)
VOL_WINDOW = 20       # sessions of pre-event realised vol used for pool filter
VOL_RATIO = 3.0       # pool candidates must be within this factor of real vol


def _realised_vol(returns: np.ndarray, pos: int) -> float:
    start = max(0, pos - VOL_WINDOW)
    end = pos
    if end - start < 5:
        return np.nan
    return float(np.std(returns[start:end], ddof=1))


def _load_daily():
    market_feats = pd.read_parquet(artifact_file("market_feats.parquet"))
    sp500 = pd.read_parquet(artifact_file("sp500.parquet"))
    daily = (market_feats[["date", "log_return", "trading_volume"]]
             .sort_values("date").reset_index(drop=True))
    daily["sp500_log_return"] = align_market_factor(
        daily["date"], sp500["date"], sp500["sp500_log_return"])
    vol = daily["trading_volume"].where(daily["trading_volume"] > 0)
    daily["log_volume"] = np.log(vol)
    return daily


def _candidate_pools(market_dates, real_positions, returns, strict: bool = False):
    """Per-event pool of valid placebo positions.

    Returns (pools, relaxation_log) where relaxation_log is a list of dicts
    describing each fallback applied. With strict=True, raises ValueError instead
    of falling back when a pool would be empty.
    """
    n = len(market_dates)
    real_months = pd.to_datetime(market_dates[real_positions]).month
    real_years = pd.to_datetime(market_dates[real_positions]).year
    real_vols = np.array([_realised_vol(returns, p) for p in real_positions])

    global_ok = np.ones(n, dtype=bool)
    global_ok[:ESTIMATION_WINDOW] = False
    global_ok[n - max(HORIZONS):] = False

    blocked = np.zeros(n, dtype=bool)
    for rp in real_positions:
        lo = max(0, rp + EVENT_WINDOW[0])
        hi = min(n, rp + EVENT_WINDOW[1] + 1)
        blocked[lo:hi] = True
    global_ok &= ~blocked

    candidate_positions = np.flatnonzero(global_ok)
    cand_months = pd.to_datetime(market_dates[candidate_positions]).month
    cand_years = pd.to_datetime(market_dates[candidate_positions]).year
    cand_vols = np.array([_realised_vol(returns, p) for p in candidate_positions])

    pools = []
    relaxation_log = []

    for i in range(len(real_positions)):
        rmonth = real_months[i]
        ryear = real_years[i]
        rvol = real_vols[i]

        ok = (cand_months == rmonth) & (cand_years != ryear)
        relaxed = None

        if np.isfinite(rvol) and ok.sum() > 0:
            with np.errstate(invalid="ignore"):
                ratio = np.where(np.isfinite(cand_vols),
                                 np.maximum(cand_vols / rvol, rvol / cand_vols),
                                 np.inf)
            vol_ok = ok & (ratio <= VOL_RATIO)
            if vol_ok.sum() >= 10:
                ok = vol_ok
            else:
                relaxed = "vol_constraint"
                relaxation_log.append({"event_idx": i, "fallback": "vol_constraint",
                                       "vol_ok_count": int(vol_ok.sum())})

        pool = candidate_positions[ok]
        if len(pool) == 0:
            if strict:
                raise ValueError(
                    f"Event {i}: no same-month different-year candidates. "
                    "Run without --strict to allow fallback."
                )
            ok2 = cand_months == rmonth
            pool = candidate_positions[ok2]
            relaxation_log.append({"event_idx": i, "fallback": "year_constraint",
                                   "month_only_count": int(ok2.sum())})
        if len(pool) == 0:
            if strict:
                raise ValueError(f"Event {i}: no candidates even after relaxing year.")
            pool = candidate_positions
            relaxation_log.append({"event_idx": i, "fallback": "last_resort",
                                   "pool_size": len(pool)})

        pools.append(pool)

    pool_sizes = [len(p) for p in pools]
    n_relaxed = len(relaxation_log)
    print(f"Pool sizes: min={min(pool_sizes)}, median={int(np.median(pool_sizes))}, "
          f"max={max(pool_sizes)}; {n_relaxed} event(s) used fallback constraints")
    return pools, relaxation_log


def _cum_ar_for_session(market, pos, horizon_max, model="market"):
    """Cumulative abnormal value for one candidate session at horizons 1..horizon_max."""
    n = len(market)
    returns_col = "log_return" if model == "market" else "log_volume"
    factor_col = "sp500_log_return"
    values = market[returns_col].to_numpy(float)
    factor = market[factor_col].to_numpy(float) if model == "market" else np.zeros(n)

    first = max(0, pos - ESTIMATION_WINDOW)
    est_rows = np.arange(first, pos)
    usable = est_rows[np.isfinite(values[est_rows]) & np.isfinite(factor[est_rows])]
    if len(usable) < MIN_ESTIMATION_ROWS:
        return np.full(horizon_max, np.nan)

    if model == "market":
        if np.var(factor[usable]) == 0:
            return np.full(horizon_max, np.nan)
        beta, alpha = np.polyfit(factor[usable], values[usable], 1)
    else:
        alpha, beta = float(np.nanmean(values[usable])), 0.0

    cum_ar = np.full(horizon_max, np.nan)
    running = 0.0
    for k in range(1, horizon_max + 1):
        idx = pos + k - 1
        if idx >= n:
            break
        v = values[idx]
        f = factor[idx]
        if not np.isfinite(v):
            break
        ar = v - (alpha + beta * f)
        running += ar
        cum_ar[k - 1] = running
    return cum_ar


def _event_positions(market_dates, event_dates, log_volume=None):
    """Map event dates to market session positions. If log_volume provided,
    also return a boolean mask of events with valid log_volume at that position."""
    positions = []
    has_volume = []
    for d in pd.to_datetime(event_dates):
        cands = np.flatnonzero(market_dates >= np.datetime64(d))
        if len(cands) and cands[0] > 0:
            pos = int(cands[0])
            positions.append(pos)
            if log_volume is not None:
                has_volume.append(np.isfinite(log_volume[pos]))
    return np.array(positions), np.array(has_volume, dtype=bool) if log_volume is not None else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b", type=int, default=B, help="Number of randomization draws")
    parser.add_argument("--strict", action="store_true",
                        help="Fail if any event pool requires constraint relaxation")
    args = parser.parse_args()
    n_draws = args.b

    daily = _load_daily()
    dataset = pd.read_parquet(artifact_file("dataset.parquet"))

    market_dates = pd.to_datetime(daily["date"]).to_numpy()
    returns = daily["log_return"].to_numpy(float)
    log_volume = daily["log_volume"].to_numpy(float)

    # Return events: all 74 with a valid market position
    real_positions, has_volume = _event_positions(market_dates, dataset["event_date"], log_volume)
    # Volume events: 66 with valid log_volume at the event session
    vol_positions = real_positions[has_volume]
    n_events_ret = len(real_positions)
    n_events_vol = len(vol_positions)
    print(f"Real events: {n_events_ret} (returns), {n_events_vol} (volume, valid log_volume)")

    pools_ret, relax_ret = _candidate_pools(market_dates, real_positions, returns, args.strict)
    pools_vol, relax_vol = _candidate_pools(market_dates, vol_positions, returns, args.strict)
    n_relax_total = len(relax_ret) + len(relax_vol)
    if n_relax_total:
        print(f"WARNING: {n_relax_total} pool(s) used fallback constraints "
              f"({len(relax_ret)} return, {len(relax_vol)} volume)")

    # Pre-compute cumulative AR for all unique candidate positions (both series)
    all_cands = np.unique(np.concatenate(pools_ret + pools_vol))
    horizon_max = max(HORIZONS)
    print(f"Pre-computing AR for {len(all_cands)} unique candidates ...")

    cum_ret_cache = {}
    cum_vol_cache = {}

    for i, pos in enumerate(all_cands):
        if i % 500 == 0:
            print(f"  {i}/{len(all_cands)} ...", flush=True)
        cum_ret_cache[pos] = _cum_ar_for_session(daily, pos, horizon_max, model="market")
        cum_vol_cache[pos] = _cum_ar_for_session(daily, pos, horizon_max, model="mean")

    pool_ret = [np.vstack([cum_ret_cache[p] for p in pool]) for pool in pools_ret]
    pool_vol = [np.vstack([cum_vol_cache[p] for p in pool]) for pool in pools_vol]

    # Observed CAAR / CAAV from the saved artifact
    obs_df = pd.read_parquet(artifact_file("event_study_caar.parquet"))
    observed = {}
    for series, col in (("return", "caar"), ("volume", "caar")):
        sub = obs_df[obs_df["series"] == ("return" if series == "return" else "volume")]
        for h in HORIZONS:
            row = sub[sub["event_time"] == h]
            if len(row):
                observed[(series, h)] = float(row.iloc[0][col])

    # Randomization draws
    rng = np.random.default_rng(RANDOM_STATE)
    h_idx = {h: h - 1 for h in HORIZONS}

    placebo = {("return", h): [] for h in HORIZONS}
    placebo.update({("volume", h): [] for h in HORIZONS})

    print(f"Running {n_draws} randomization iterations ...")
    for b in range(n_draws):
        if b % 1000 == 0:
            print(f"  iter {b}/{n_draws}", flush=True)

        idx_ret = [rng.integers(len(pools_ret[i])) for i in range(n_events_ret)]
        idx_vol = [rng.integers(len(pools_vol[i])) for i in range(n_events_vol)]
        for h in HORIZONS:
            hi = h_idx[h]
            vals_ret = np.array([pool_ret[i][idx_ret[i], hi] for i in range(n_events_ret)])
            vals_vol = np.array([pool_vol[i][idx_vol[i], hi] for i in range(n_events_vol)])
            placebo[("return", h)].append(np.nanmean(vals_ret))
            placebo[("volume", h)].append(np.nanmean(vals_vol))

    n_events_by_series = {"return": n_events_ret, "volume": n_events_vol}

    # Build output table — rank-based two-sided p-value
    rows = []
    for series in ("return", "volume"):
        for h in HORIZONS:
            dist = np.array(placebo[(series, h)])
            obs_val = observed.get((series, h), np.nan)
            if np.isfinite(obs_val):
                # Rank of |obs| in {|d_1|,...,|d_B|, |obs|} from top (1-indexed)
                n_as_extreme = int(np.sum(np.abs(dist) >= np.abs(obs_val)))
                p_rand = float((1 + n_as_extreme) / (1 + n_draws))
            else:
                n_as_extreme = np.nan
                p_rand = np.nan
            rows.append({
                "series": series,
                "horizon": h,
                "n_events": n_events_by_series[series],
                "observed": obs_val,
                "placebo_mean": float(np.nanmean(dist)),
                "placebo_sd": float(np.nanstd(dist, ddof=1)),
                "placebo_p025": float(np.nanpercentile(dist, 2.5)),
                "placebo_p975": float(np.nanpercentile(dist, 97.5)),
                "n_placebo_as_extreme": n_as_extreme,
                "p_randomization": p_rand,
                "B": n_draws,
                "n_relaxed_pools": len(relax_ret) if series == "return" else len(relax_vol),
            })
            print(f"{series} h={h:2d}: observed={obs_val:+.5f}  "
                  f"placebo mean={np.nanmean(dist):+.5f} sd={np.nanstd(dist):.5f}  "
                  f"p_rand={p_rand:.4f}")

    result = pd.DataFrame(rows)
    save_frame(result, "event_study_randomization",
               f"Randomization inference for event-study CAAR/CAAV: "
               f"B={n_draws} placebo draws per horizon, rank-based two-sided p-value. "
               f"Returns n={n_events_ret}, volume n={n_events_vol}. "
               f"MIN_ESTIMATION_ROWS={MIN_ESTIMATION_ROWS}.")

    provenance = {
        "script": "scripts/placebo_randomization_test.py",
        "random_state": RANDOM_STATE,
        "B": n_draws,
        "horizons": list(HORIZONS),
        "exclusion_rule": (
            "Candidates excluded from each real event's window [-5, +20]. "
            "Pool filtered to same calendar month, different year, "
            f"vol ratio <= {VOL_RATIO} (20-session realised vol)."
        ),
        "vol_window": VOL_WINDOW,
        "vol_ratio_filter": VOL_RATIO,
        "min_estimation_rows": MIN_ESTIMATION_ROWS,
        "n_events_return": int(n_events_ret),
        "n_events_volume": int(n_events_vol),
        "n_relaxed_pools_return": len(relax_ret),
        "n_relaxed_pools_volume": len(relax_vol),
        "relaxation_log_return": relax_ret,
        "relaxation_log_volume": relax_vol,
        "estimation_window": ESTIMATION_WINDOW,
        "note": (
            "Kolari-Pynnonen (2010) is uninformative in this single-index design "
            "(mean pairwise residual correlation 0.998 for returns, 1.000 for volume). "
            "Volume series uses 66 events (those with valid log_volume at event session). "
            f"MIN_ESTIMATION_ROWS={MIN_ESTIMATION_ROWS} matches src.targets.abnormal_returns. "
            "p-value: rank-based two-sided = (1 + #{|b| >= |obs|}) / (1 + B)."
        ),
    }
    prov_path = (ROOT / "artifacts" / "tables"
                 / "event_study_randomization.provenance.json")
    prov_path.write_text(json.dumps(provenance, indent=2))
    print(f"Wrote event_study_randomization.parquet ({len(result)} rows)")
    print("Wrote event_study_randomization.provenance.json")


if __name__ == "__main__":
    main()
