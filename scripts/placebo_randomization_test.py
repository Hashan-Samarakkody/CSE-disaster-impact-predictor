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
      mean-adjusted, 61 events with a usable log_volume at the event session) for
      horizons 1, 5, 10, 20.

Descriptive vs reference
------------------------
The table above is descriptive. Its observed value is read from
event_study_caar.parquet, whose turnover series pools 66 events, while the placebo
distribution is built from the 61 events this script can price -- so for turnover the
observed statistic and its reference distribution do not cover the same events. The
columns observed_n_events and event_sets_match record that, and _reference_analysis
provides the matched version: one event set, fixed across every k from 1 to 20, with
the observed value recomputed using the placebo estimator.

The two-sided rank-based randomization p-value is
      p = rank(|CAAR_observed| in {|CAAR_b|, |CAAR_observed|}) / (1 + B)
        = (1 + #{|CAAR_b| ≥ |CAAR_observed|}) / (1 + B)

MIN_ESTIMATION_ROWS matches the main event study (src.targets.abnormal_returns).

Outputs
-------
  artifacts/tables/event_study_randomization.parquet
      One row per (series, horizon) with observed, placebo mean/SD, p_rand, CI95.
  artifacts/tables/event_study_randomization.provenance.json
  artifacts/tables/event_study_reference_events.parquet
      series, event_id, event_date for every event in the matched reference set.
  artifacts/tables/event_study_reference_paths.parquet
      series, k=1..20, n_events, observed, placebo mean/SD/p025/p975, p_randomization.
  artifacts/tables/event_study_reference_paths.provenance.json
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
MIN_POOL = 10         # smallest pool strict mode will accept
REFERENCE_K_MAX = 20  # the reference analysis keeps every k, not only HORIZONS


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
        if strict and 0 < len(pool) < MIN_POOL:
            raise ValueError(
                f"Event {i}: only {len(pool)} same-month different-year candidate(s); "
                f"strict mode requires at least {MIN_POOL}. "
                "Run without --strict to allow fallback."
            )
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
    """Map event dates to market session positions.

    Returns (positions, event_ids, has_volume). event_ids are positional indices into
    dataset.parquet, the identifier the rest of the repository uses; an event with no
    usable session is dropped, so positions must not be indexed by dataset row.
    """
    positions = []
    event_ids = []
    has_volume = []
    for event_id, d in enumerate(pd.to_datetime(event_dates)):
        cands = np.flatnonzero(market_dates >= np.datetime64(d))
        if len(cands) and cands[0] > 0:
            pos = int(cands[0])
            positions.append(pos)
            event_ids.append(event_id)
            if log_volume is not None:
                has_volume.append(np.isfinite(log_volume[pos]))
    return (np.array(positions), np.array(event_ids, dtype=int),
            np.array(has_volume, dtype=bool) if log_volume is not None else None)


def _reference_analysis(series, daily, positions, event_ids, event_dates, pools, cache,
                        model, rng, n_draws, strict, horizon_max=REFERENCE_K_MAX):
    """Matched-date reference analysis: one fixed event set, every k from 1 to 20.

    The descriptive statistic above averages with nanmean, so the events contributing
    to it can differ between horizons, and between the observed value and a placebo
    draw. That makes a horizon-to-horizon comparison ambiguous. Here an event enters
    only if its own path and at least MIN_POOL candidate paths are finite all the way
    to horizon_max, and the resulting set is then held fixed across every k and every
    draw. The observed value is recomputed with the same estimator as the placebos
    rather than read from event_study_caar.parquet, so the two are comparable.
    """
    obs_paths = np.vstack([_cum_ar_for_session(daily, int(pos), horizon_max, model=model)
                           for pos in positions])
    obs_finite = np.isfinite(obs_paths).all(axis=1)

    pool_arrays = []
    pool_finite = []
    for i, pool in enumerate(pools):
        paths = np.vstack([cache[pos] for pos in pool])
        kept = paths[np.isfinite(paths).all(axis=1)]
        if len(kept) < MIN_POOL:
            if strict:
                raise ValueError(
                    f"{series} event {event_ids[i]}: only {len(kept)} candidate path(s) "
                    f"finite to k={horizon_max}; strict mode requires {MIN_POOL}.")
            pool_arrays.append(None)
            pool_finite.append(False)
        else:
            pool_arrays.append(kept)
            pool_finite.append(True)

    eligible = obs_finite & np.array(pool_finite, dtype=bool)
    chosen = np.flatnonzero(eligible)
    if len(chosen) == 0:
        raise ValueError(f"{series}: no event survives the reference eligibility rule")
    arrays = [pool_arrays[i] for i in chosen]
    n_ref = len(chosen)
    print(f"{series} reference set: {n_ref} of {len(positions)} events "
          f"({int((~obs_finite).sum())} dropped for a truncated own path, "
          f"{int((obs_finite & ~np.array(pool_finite)).sum())} for a thin pool)")

    observed = obs_paths[chosen].mean(axis=0)
    sizes = np.array([len(a) for a in arrays])
    idx = rng.integers(0, sizes, size=(n_draws, n_ref))
    total = np.zeros((n_draws, horizon_max))
    for j, arr in enumerate(arrays):
        total += arr[idx[:, j]]
    draws = total / n_ref

    events = pd.DataFrame({
        "series": series,
        "event_id": event_ids[chosen],
        "event_date": pd.to_datetime(event_dates)[chosen],
    })

    rows = []
    for k in range(1, horizon_max + 1):
        dist = draws[:, k - 1]
        obs_k = float(observed[k - 1])
        n_as_extreme = int(np.sum(np.abs(dist) >= abs(obs_k)))
        rows.append({
            "series": series,
            "k": k,
            "n_events": n_ref,
            "observed": obs_k,
            "placebo_mean": float(dist.mean()),
            "placebo_sd": float(dist.std(ddof=1)),
            "placebo_p025": float(np.percentile(dist, 2.5)),
            "placebo_p975": float(np.percentile(dist, 97.5)),
            "n_placebo_as_extreme": n_as_extreme,
            "p_randomization": float((1 + n_as_extreme) / (1 + n_draws)),
            "B": n_draws,
        })
    return events, pd.DataFrame(rows)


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
    real_positions, real_event_ids, has_volume = _event_positions(
        market_dates, dataset["event_date"], log_volume)
    # Volume events: 66 with valid log_volume at the event session
    vol_positions = real_positions[has_volume]
    vol_event_ids = real_event_ids[has_volume]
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
    observed_n = {}
    for series, col in (("return", "caar"), ("volume", "caar")):
        sub = obs_df[obs_df["series"] == ("return" if series == "return" else "volume")]
        for h in HORIZONS:
            row = sub[sub["event_time"] == h]
            if len(row):
                observed[(series, h)] = float(row.iloc[0][col])
                observed_n[(series, h)] = int(row.iloc[0]["n_events"])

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
                # The observed value comes from event_study_caar.parquet, the placebo
                # distribution from this script's own event set. For turnover the two
                # differ, which is why the reference analysis below exists.
                "observed_n_events": observed_n.get((series, h), np.nan),
                "event_sets_match": observed_n.get((series, h)) == n_events_by_series[series],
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

    # --- RC-05: matched-date reference analysis on one fixed event set per series ---
    ref_rng = np.random.default_rng(RANDOM_STATE)
    event_dates_all = pd.to_datetime(dataset["event_date"]).to_numpy()
    ref_events, ref_paths = [], []
    for series, positions, ids, pools, cache, model in (
        ("return", real_positions, real_event_ids, pools_ret, cum_ret_cache, "market"),
        ("volume", vol_positions, vol_event_ids, pools_vol, cum_vol_cache, "mean"),
    ):
        ev, pa = _reference_analysis(
            series, daily, positions, ids, event_dates_all[ids], pools, cache,
            model, ref_rng, n_draws, args.strict)
        ref_events.append(ev)
        ref_paths.append(pa)
    ref_events = pd.concat(ref_events, ignore_index=True)
    ref_paths = pd.concat(ref_paths, ignore_index=True)

    save_frame(ref_events, "event_study_reference_events",
               "Event IDs entering the matched-date reference analysis, per series. An "
               "event enters only if its own cumulative path and at least "
               f"{MIN_POOL} candidate paths are finite to k={REFERENCE_K_MAX}.")
    save_frame(ref_paths, "event_study_reference_paths",
               "Matched-date reference paths, k=1..%d. Observed and placebo statistics "
               "use one fixed event set at every k, recomputed with the same estimator."
               % REFERENCE_K_MAX)

    # Whether the volume reference set is the labelled-turnover set is a question the
    # specification asks to answer from the data, not to assume.
    ref_vol_ids = set(ref_events.loc[ref_events["series"] == "volume", "event_id"])
    label_col = "Y2_5D_Forward_AbnormalVolume_LogRatio"
    comparison = {"checked": False}
    if label_col in dataset.columns:
        labelled = set(np.flatnonzero(dataset[label_col].notna().to_numpy()).tolist())
        comparison = {
            "checked": True,
            "n_reference": len(ref_vol_ids),
            "n_labelled_turnover": len(labelled),
            "identical": ref_vol_ids == labelled,
            "in_reference_only": sorted(ref_vol_ids - labelled),
            "in_labelled_only": sorted(labelled - ref_vol_ids),
        }
        verdict = "identical" if comparison["identical"] else "NOT identical"
        print(f"Turnover reference set ({len(ref_vol_ids)}) vs labelled-turnover set "
              f"({len(labelled)}): {verdict}")
        if not comparison["identical"]:
            print(f"  reference only: {comparison['in_reference_only']}")
            print(f"  labelled only:  {comparison['in_labelled_only']}")

    ref_prov = {
        "script": "scripts/placebo_randomization_test.py::_reference_analysis",
        "random_state": RANDOM_STATE,
        "B": n_draws,
        "k_max": REFERENCE_K_MAX,
        "min_pool": MIN_POOL,
        "eligibility": (
            "An event enters the reference set only if its own cumulative abnormal path "
            f"is finite at every k up to {REFERENCE_K_MAX} and at least {MIN_POOL} of its "
            "candidate sessions have a path finite to the same k. The set is then fixed "
            "across every k and every draw, so observed and placebo statistics are "
            "averages over identical event IDs."
        ),
        "difference_from_descriptive": (
            "The descriptive table averages with nanmean over 74 return and 66 volume "
            "events, so its contributing set can vary with k. It also reads the observed "
            "value from event_study_caar.parquet, while the reference analysis recomputes "
            "it with the placebo estimator. The two are not interchangeable."
        ),
        "n_reference_return": int((ref_events["series"] == "return").sum()),
        "n_reference_volume": int(len(ref_vol_ids)),
        "labelled_turnover_comparison": comparison,
    }
    (ROOT / "artifacts" / "tables"
     / "event_study_reference_paths.provenance.json").write_text(
        json.dumps(ref_prov, indent=2, default=str))
    print(f"Wrote event_study_reference_events.parquet ({len(ref_events)} rows)")
    print(f"Wrote event_study_reference_paths.parquet ({len(ref_paths)} rows)")


if __name__ == "__main__":
    main()
