"""Censoring-aware evaluation for Y3 (recovery duration)."""

from __future__ import annotations

import numpy as np
import pandas as pd

PROB_TIMES = (10.0, 20.0, 30.0, 60.0, 90.0)


def harrell_c_index(durations, event_observed, predicted_duration) -> float:
    """Concordance between predicted and actual duration ORDER. `predicted_duration` is a
    time-like score (higher = predicted slower recovery), matching lifelines' convention
    for AFT medians, not a hazard/risk score, which points the other way."""
    from lifelines.utils import concordance_index

    d = np.asarray(durations, dtype=float)
    p = np.asarray(predicted_duration, dtype=float)
    e = np.asarray(event_observed, dtype=bool)
    if len(np.unique(p)) < 2 or e.sum() < 2:
        return float("nan")
    return float(concordance_index(d, p, event_observed=e))


def km_censoring_survival(durations, event_observed):
    """Kaplan-Meier estimate of G(t) = P(censoring time > t) from training-fold data.

    Fit by flipping the event indicator. Returns a callable t -> G(t) using
    left limits G(t-) = P(C >= t) (pre-jump value at t), so IPCW weights for
    events at exactly t use the probability of censoring BEFORE t.

    Returns NaN (not 0) when G(t) = 0 — the caller must handle unavailable weights.
    No floor is applied; observations with G=0 are excluded from Brier sums.
    """
    from lifelines import KaplanMeierFitter

    dur = np.asarray(durations, float)
    evt = ~np.asarray(event_observed, bool)  # flip: censoring events
    km = KaplanMeierFitter().fit(dur, event_observed=evt)

    def G(t):
        t_arr = np.atleast_1d(np.asarray(t, float))
        # Left limit: G(t-) = predict at t - epsilon (use t - 1e-9 for continuity)
        t_left = np.where(t_arr > 0, t_arr - 1e-9, t_arr)
        vals = np.atleast_1d(np.asarray(km.predict(t_left), dtype=float))
        # Return nan where G=0 so callers can exclude those observations
        vals = np.where(vals <= 0, np.nan, vals)
        return vals

    return G


# Keep backward-compatible alias (internal; callers outside should use km_censoring_survival)
_km_censoring_survival = km_censoring_survival


def integrated_brier_score(
    durations,
    event_observed,
    survival_at,
    times=PROB_TIMES,
    G_fn=None,
    train_durations=None,
    train_event_observed=None,
):
    """IPCW Brier score — trapezoidal time-average (Graf et al., 1999).

    Parameters
    ----------
    durations, event_observed : held-out test observations.
    survival_at : (n, len(times)) array of predicted S(t) for each test observation.
    times : evaluation time points; must be sorted ascending.
    G_fn : censoring survival callable G(t) -> array, estimated from TRAINING fold.
           If None and train_durations/train_event_observed are provided, it is fitted
           from those. If neither is provided, it is estimated from the held-out data
           (deprecated; raises a warning).
    train_durations, train_event_observed : training-fold data for fitting G when
           G_fn is None.

    Returns
    -------
    dict with keys:
      brier_by_time      : {t: Brier score}
      integrated_brier_score : trapezoidal average over [min(times), max(times)]
      n_contributing     : {t: number of observations with finite G weight}
      times_used         : list of times
    """
    import warnings as _warnings

    d = np.asarray(durations, dtype=float)
    e = np.asarray(event_observed, dtype=bool)
    S = np.asarray(survival_at, dtype=float)
    times_arr = np.asarray(times, dtype=float)

    if G_fn is None:
        if train_durations is not None and train_event_observed is not None:
            G_fn = km_censoring_survival(train_durations, train_event_observed)
        else:
            _warnings.warn(
                "integrated_brier_score: G_fn not supplied and no training-fold data "
                "provided — estimating G from held-out data. Pass train_durations and "
                "train_event_observed for correct IPCW.",
                UserWarning, stacklevel=2,
            )
            G_fn = km_censoring_survival(d, e)

    per_time = []
    n_contributing = {}

    for j, t in enumerate(times_arr):
        recovered_by_t = e & (d <= t)
        at_risk = d > t

        g_at_t = float(G_fn(np.atleast_1d(np.array([t])))[0])

        w = np.full(len(d), np.nan)
        # Events recovered before t: weight = 1 / G(T_i-)
        g_event_left = G_fn(d)  # G(T_i-) for all observations
        valid_event = recovered_by_t & np.isfinite(g_event_left) & (g_event_left > 0)
        w[valid_event] = 1.0 / g_event_left[valid_event]

        # At-risk (not yet recovered, not censored): weight = 1 / G(t)
        if np.isfinite(g_at_t) and g_at_t > 0:
            w[at_risk] = 1.0 / g_at_t

        finite_mask = np.isfinite(w)
        n_fin = int(finite_mask.sum())
        n_contributing[float(t)] = n_fin

        if n_fin == 0:
            per_time.append(np.nan)
            continue

        target = at_risk.astype(float)
        bs = float(np.nansum(w * (target - S[:, j]) ** 2) / len(d))
        per_time.append(bs)

    per_time_arr = np.asarray(per_time, dtype=float)

    # Trapezoidal integration over [min(times), max(times)], divided by interval length
    t_min, t_max = float(times_arr[0]), float(times_arr[-1])
    interval = t_max - t_min
    if interval > 0 and np.any(np.isfinite(per_time_arr)):
        ibs = float(np.trapezoid(
            np.where(np.isfinite(per_time_arr), per_time_arr, 0.0),
            times_arr
        ) / interval)
    else:
        ibs = float("nan")

    return {
        "brier_by_time": dict(zip(map(float, times_arr), per_time)),
        "integrated_brier_score": ibs,
        "n_contributing": n_contributing,
        "times_used": list(map(float, times_arr)),
    }


def probability_calibration(durations, event_observed, cdf_at, times=PROB_TIMES):
    """Predicted mean P(T <= t) against the Kaplan-Meier observed 1 - S_KM(t)."""
    from lifelines import KaplanMeierFitter

    d = np.asarray(durations, dtype=float)
    e = np.asarray(event_observed, dtype=bool)
    km = KaplanMeierFitter().fit(d, event_observed=e)
    F = np.asarray(cdf_at, dtype=float)
    rows = []
    for j, t in enumerate(times):
        observed = float(1.0 - km.predict(t))
        predicted = float(np.mean(F[:, j]))
        rows.append({"t": float(t), "predicted_P_T_le_t": predicted,
                     "observed_KM_P_T_le_t": observed,
                     "calibration_gap": predicted - observed})
    return pd.DataFrame(rows)


def uncensored_point_errors(durations, event_observed, predicted_duration) -> dict:
    """MAE / median absolute error / RMSE over GENUINELY OBSERVED recoveries only."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(event_observed, dtype=bool)
    p = np.asarray(predicted_duration, dtype=float)
    if e.sum() == 0:
        return {"n_uncensored": 0, "mae_uncensored": np.nan,
                "median_abs_error_uncensored": np.nan, "rmse_uncensored": np.nan}
    err = p[e] - d[e]
    return {"n_uncensored": int(e.sum()),
            "mae_uncensored": float(np.mean(np.abs(err))),
            "median_abs_error_uncensored": float(np.median(np.abs(err))),
            "rmse_uncensored": float(np.sqrt(np.mean(err ** 2)))}


def cluster_bootstrap_ci(stat_fn, cluster_ids, n_boot=2000, random_state=42, alpha=0.05,
                         return_draws=False):
    """Episode-clustered bootstrap CI for any statistic computed from a row-index array
    (protocol 3.2). `stat_fn(idx) -> float`; NaN draws are dropped. With
    `return_draws=True` also returns the draw array, so a caller can read a one-sided
    bootstrap p-value off it (e.g. share of draws at or below chance concordance) without
    re-running the resampling."""
    rng = np.random.default_rng(random_state)
    cids = np.asarray(cluster_ids)
    clusters = np.unique(cids)
    members = [np.flatnonzero(cids == c) for c in clusters]
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), size=len(clusters))
        idx = np.concatenate([members[c] for c in pick])
        v = stat_fn(idx)
        if np.isfinite(v):
            draws.append(v)
    if len(draws) < 100:
        return (float("nan"), float("nan"), np.asarray(draws)) if return_draws else (
            float("nan"), float("nan"))
    lo, hi = (float(v) for v in np.quantile(draws, [alpha / 2, 1 - alpha / 2]))
    return (lo, hi, np.asarray(draws)) if return_draws else (lo, hi)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 300
    true_t = rng.exponential(20, n)
    cens_t = rng.exponential(60, n)
    d = np.minimum(true_t, cens_t)
    e = true_t <= cens_t

    # A predictor perfectly ordered with the truth must beat a pure-noise one.
    good = harrell_c_index(d, e, true_t)
    noise = harrell_c_index(d, e, rng.normal(size=n))
    assert good > 0.95, good
    assert abs(noise - 0.5) < 0.1, noise

    # IBS: the true exponential survival curve must score better than a flat 0.5.
    times = np.array(PROB_TIMES)
    S_true = np.exp(-np.outer(np.ones(n), times) / 20.0)
    ibs_true = integrated_brier_score(d, e, S_true,
                                       train_durations=d, train_event_observed=e)["integrated_brier_score"]
    ibs_flat = integrated_brier_score(d, e, np.full((n, len(times)), 0.5),
                                       train_durations=d, train_event_observed=e)["integrated_brier_score"]
    assert ibs_true < ibs_flat, (ibs_true, ibs_flat)

    cal = probability_calibration(d, e, 1.0 - S_true)
    assert cal["calibration_gap"].abs().max() < 0.1, cal

    pe = uncensored_point_errors(d, e, true_t)
    assert pe["mae_uncensored"] < 1e-9 and pe["n_uncensored"] == int(e.sum())

    lo, hi = cluster_bootstrap_ci(lambda i: harrell_c_index(d[i], e[i], true_t[i]),
                                  np.arange(n) // 3, n_boot=300)
    assert lo > 0.5 and hi <= 1.0, (lo, hi)
    lo2, hi2, draws = cluster_bootstrap_ci(lambda i: harrell_c_index(d[i], e[i], true_t[i]),
                                           np.arange(n) // 3, n_boot=300, return_draws=True)
    assert (lo2, hi2) == (lo, hi) and len(draws) >= 100

    print(f"survival_metrics.py self-check passed (c={good:.3f}, IBS={ibs_true:.4f})")
