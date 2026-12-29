"""Y3 improvement grid (ablations B2-B5),  censoring-aware recovery-duration modelling."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.survival_metrics import (PROB_TIMES, cluster_bootstrap_ci,
                                             harrell_c_index, integrated_brier_score,
                                             probability_calibration,
                                             uncensored_point_errors)
from src.evaluation.verification import build_episode_ids
from src.models.survival_recovery import aalen_johansen_recovery, competing_risk_codes
from src.training.walk_forward import (MEDIAN_IMPUTE_COLS, generate_walk_forward_splits,
                                       median_impute_from_train, purge_horizon_overlap)
from src.utils.artifact_store import artifact_file, save_frame

ART = ROOT / "artifacts"
RANDOM_STATE = 42
TRAIN_WINDOW, TEST_WINDOW, STEP = 30, 10, 10
CAP = 90.0
DURATION_EPS = 0.5          # same interval-censoring shift AFTRecoveryModel uses
PENALIZER = 0.1
TIME_GRID = np.arange(0.0, CAP + 1.0, 1.0)
# Pre-specified: Cox PH is fitted only where the effective event count supports it.
COX_MIN_EVENTS = 12
COX_MAX_FEATURES = 5

warnings.filterwarnings("ignore")


# curve helpers

def _median_from_curve(surv_grid):
    """First grid time where S(t) <= 0.5, read numerically off the predicted curve.
    Uniform across every model here (AFT, two-stage mixture, Kaplan-Meier baseline), so
    no model's median is defined by a different convention than another's."""
    below = surv_grid <= 0.5
    out = np.full(surv_grid.shape[0], CAP)
    any_below = below.any(axis=1)
    out[any_below] = TIME_GRID[below[any_below].argmax(axis=1)]
    return out


def _aft_survival(model, X, grid=TIME_GRID):
    """S(t) on `grid` for each row of X. lifelines works on the shifted duration scale
    (`t + DURATION_EPS`), so the grid is shifted before the lookup and not after."""
    sf = model.predict_survival_function(X, times=grid + DURATION_EPS)
    return np.clip(sf.to_numpy().T, 0.0, 1.0)      # (n_rows, n_times)


def fit_aft(kind, X, durations, observed):
    from lifelines import LogNormalAFTFitter, WeibullAFTFitter
    from lifelines.exceptions import ConvergenceError

    fitter = (WeibullAFTFitter if kind == "weibull" else LogNormalAFTFitter)(penalizer=PENALIZER)
    df = pd.DataFrame(X).copy()
    df["_duration"] = np.asarray(durations, float) + DURATION_EPS
    df["_observed"] = np.asarray(observed, bool)
    if len(df) < 8 or df["_observed"].sum() < 4 or (~df["_observed"]).sum() < 1:
        return None                                  # degenerate fold: caller falls back to KM
    try:
        fitter.fit(df, duration_col="_duration", event_col="_observed")
    except (ConvergenceError, np.linalg.LinAlgError, ValueError):
        return None
    return fitter


def fit_cox(X, durations, observed):
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError

    df = pd.DataFrame(X).copy()
    df["_duration"] = np.asarray(durations, float) + DURATION_EPS
    df["_observed"] = np.asarray(observed, bool)
    if df["_observed"].sum() < COX_MIN_EVENTS or df.shape[1] - 2 > COX_MAX_FEATURES:
        return None
    try:
        cph = CoxPHFitter(penalizer=PENALIZER)
        cph.fit(df, duration_col="_duration", event_col="_observed")
    except (ConvergenceError, np.linalg.LinAlgError, ValueError):
        return None
    return cph


def km_curve(durations, observed, n_rows):
    """Training-fold Kaplan-Meier baseline: the same marginal curve for every test row.
    This is the pre-declared Y3 survival baseline (protocol 3.3)."""
    from lifelines import KaplanMeierFitter

    km = KaplanMeierFitter().fit(np.asarray(durations, float) + DURATION_EPS,
                                 event_observed=np.asarray(observed, bool))
    s = np.atleast_1d(np.asarray(km.predict(TIME_GRID + DURATION_EPS), dtype=float))
    return np.tile(np.clip(s, 0.0, 1.0), (n_rows, 1))


# main

def _concordance_rank(X_tr: pd.DataFrame, y_tr, obs_tr):
    """Rank feature columns by univariate Harrell c-index on training data.

    Uses the larger of c and 1-c (direction-agnostic) so a feature that predicts
    *shorter* duration is ranked equally to one that predicts *longer* duration.
    Avoids RF importance on censored duration, which is biased when censoring is high.
    """
    scores = []
    for col in X_tr.columns:
        x = X_tr[col].to_numpy(float)
        c = harrell_c_index(y_tr, obs_tr, x)
        scores.append(max(c, 1.0 - c))
    order = np.argsort(scores)[::-1]
    return X_tr.columns.to_numpy()[order]


def main(exclude_competing: bool = False):
    """Fit the recovery grid.

    Landmark cohort: only events where a post-event drawdown occurred (Rachev A4).
    No-drawdown events are excluded entirely — their duration=0 is a structural
    zero, not ordinary censoring, and cannot be modelled by AFT/Cox.

    Feature selection uses concordance-based ranking (Rachev A5): univariate
    Harrell c-index on the training fold rather than RF importance on the raw
    (censored) duration, which is biased when censoring is non-negligible.

    `exclude_competing` drops the events censored by a subsequent qualifying disaster, so
    the competing-risks treatment and the drop-them treatment can be compared (T2). Its
    artifacts carry the `_excl_competing` suffix and never overwrite the primary run.
    """
    suffix = "_excl_competing" if exclude_competing else ""
    data = pd.read_parquet(artifact_file("dataset.parquet")).reset_index(drop=True)

    # Landmark restriction (A4): restrict survival cohort to drawdown events only.
    # dataset_row keeps each cohort member's index in the full dataset, so every
    # exported prediction still names the event it was scored on.
    n_total = len(data)
    dataset_row = np.flatnonzero(data["Y3_drawdown_occurred"].to_numpy(bool))
    data = data.loc[dataset_row].reset_index(drop=True)
    print(f"Landmark cohort: {len(data)} drawdown events "
          f"(excluded {n_total - len(data)} no-drawdown events)", flush=True)

    if exclude_competing:
        keep = (data["Y3_censor_reason"] != "next_disaster").to_numpy(bool)
        print(f"SENSITIVITY RUN: dropping {int((~keep).sum())} events censored by a "
              f"subsequent qualifying disaster", flush=True)
        dataset_row = dataset_row[keep]
        data = data.loc[keep].reset_index(drop=True)
    feature_cols = json.loads((artifact_file("feature_spec.json")).read_text())["FEATURE_COLS"]
    event_dates = pd.to_datetime(data["event_date"])
    y = data["Y3_ASPI_Recovery_Time"].to_numpy(float)
    observed = ~data["Y3_censored"].to_numpy(bool)
    drawdown = data["Y3_drawdown_occurred"].to_numpy(bool)
    end_dates = data["Y3_label_end_date"]
    event_codes = competing_risk_codes(observed, data["Y3_censor_reason"])

    print(f"{len(data)} events | {observed.sum()} observed recoveries | "
          f"{(~observed).sum()} censored", flush=True)
    print("censor reasons:", data["Y3_censor_reason"].value_counts().to_dict(), flush=True)

    splits = list(generate_walk_forward_splits(len(data), TRAIN_WINDOW, TEST_WINDOW, STEP))
    rows = []
    all_train_dur = []
    all_train_obs = []

    for fold_i, split in enumerate(splits):
        purged = purge_horizon_overlap(split, event_dates, end_dates)
        tr, te = purged.train_index, split.test_index
        if len(tr) < 10 or len(te) == 0:
            print(f"  fold {fold_i}: skipped (train={len(tr)})")
            continue

        X_tr_raw, X_te_raw = data.loc[tr, feature_cols], data.loc[te, feature_cols]
        X_tr, X_te = median_impute_from_train(
            X_tr_raw, X_te_raw, cols=[c for c in MEDIAN_IMPUTE_COLS if c in feature_cols])
        X_tr, X_te = X_tr.fillna(0.0), X_te.fillna(0.0)
        y_tr, obs_tr, dd_tr = y[tr], observed[tr], drawdown[tr]
        all_train_dur.extend(y_tr.tolist())
        all_train_obs.extend(obs_tr.tolist())

        km_base = km_curve(y_tr, obs_tr, len(te))
        preds = {"km_train_baseline": km_base}
        # Competing-risks arm (T2). The Kaplan-Meier baseline above treats a subsequent
        # disaster as independent censoring; this one treats it as the competing event it
        # is, so it never credits a recovery to an event that was overtaken first.
        aj = aalen_johansen_recovery(y_tr, event_codes[tr], TIME_GRID)
        preds["aalen_johansen_competing_risks"] = np.tile(aj, (len(te), 1))
        # Constant training-fold median recovery, as a flat step curve, the second
        # pre-declared baseline (protocol 3.3).
        med = float(_median_from_curve(km_base[:1])[0])
        preds["train_median_baseline"] = np.tile(
            (TIME_GRID < med).astype(float), (len(te), 1))

        # Concordance-based feature ranking (A5): rank by univariate c-index on
        # training duration, then slice top-k. Censoring-aware; avoids RF importance
        # on raw censored duration which is biased under non-negligible censoring.
        ranked_cols = _concordance_rank(X_tr, y_tr, obs_tr)
        for k in (5, 10, 20):
            if k > len(feature_cols):
                continue
            top_k = ranked_cols[:k]
            Xs_tr, Xs_te = X_tr[top_k], X_te[top_k]

            for kind in ("weibull", "lognormal"):
                m = fit_aft(kind, Xs_tr, y_tr, obs_tr)
                preds[f"aft_{kind}_k{k}"] = (_aft_survival(m, Xs_te) if m is not None
                                             else km_base.copy())

                # Two-stage: P(drawdown) x AFT fitted on drawdown rows only. A row with
                # no drawdown recovered at t=0 by construction, so its S(t) is 0 for
                # every t >= 0, the mixture is p * S_aft(t), not a shifted curve.
                if dd_tr.sum() >= 8 and (~dd_tr).sum() >= 2:
                    clf = Pipeline([("s", StandardScaler()),
                                    ("m", LogisticRegression(max_iter=5000, C=1.0))])
                    clf.fit(Xs_tr, dd_tr.astype(int))
                    p_dd = clf.predict_proba(Xs_te)[:, 1]
                    m2 = fit_aft(kind, Xs_tr[dd_tr], y_tr[dd_tr], obs_tr[dd_tr])
                    s_dd = (_aft_survival(m2, Xs_te) if m2 is not None
                            else km_curve(y_tr[dd_tr], obs_tr[dd_tr], len(te)))
                    preds[f"two_stage_{kind}_k{k}"] = p_dd[:, None] * s_dd

            if k <= COX_MAX_FEATURES:
                cox = fit_cox(Xs_tr, y_tr, obs_tr)
                if cox is not None:
                    sf = cox.predict_survival_function(Xs_te, times=TIME_GRID + DURATION_EPS)
                    preds[f"cox_k{k}"] = np.clip(sf.to_numpy().T, 0.0, 1.0)

        for name, surv in preds.items():
            median = _median_from_curve(surv)
            for j, row in enumerate(te):
                rec = {"fold": fold_i, "row": int(dataset_row[row]),
                       "cohort_row": int(row), "model": name,
                       "duration": float(y[row]), "event_observed": bool(observed[row]),
                       "drawdown_occurred": bool(drawdown[row]),
                       "pred_median": float(median[j])}
                for t in PROB_TIMES:
                    s = float(np.interp(t, TIME_GRID, surv[j]))
                    rec[f"P_T_le_{int(t)}"] = 1.0 - s
                rec["_surv"] = [float(v) for v in np.interp(PROB_TIMES, TIME_GRID, surv[j])]
                rows.append(rec)
        print(f"  fold {fold_i}: train={len(tr)} test={len(te)} models={len(preds)}", flush=True)

    oof = pd.DataFrame(rows)
    surv_mat = np.vstack(oof.pop("_surv").to_numpy())
    save_frame(oof, f"recovery_grid_predictions{suffix}",
               "Out-of-fold survival predictions." + (" Sensitivity run excluding events censored by a subsequent disaster." if suffix else ""))
    print(f"\nwrote recovery_grid_predictions.parquet ({len(oof)} rows, {oof.model.nunique()} models)")

    # metrics
    episodes_all = build_episode_ids(event_dates)
    metrics, calib = [], []
    for name, g in oof.groupby("model", sort=False):
        mask = (oof["model"] == name).to_numpy()
        S = surv_mat[mask]
        d = g["duration"].to_numpy(float)
        e = g["event_observed"].to_numpy(bool)
        p = g["pred_median"].to_numpy(float)
        cl = episodes_all[g["cohort_row"].to_numpy()]

        c = harrell_c_index(d, e, p)
        lo, hi, draws = cluster_bootstrap_ci(lambda i: harrell_c_index(d[i], e[i], p[i]),
                                             cl, random_state=RANDOM_STATE, return_draws=True)
        # One-sided bootstrap p against chance concordance, for the Holm correction below.
        p_one_sided = float(np.mean(draws <= 0.5)) if len(draws) >= 100 else np.nan
        ibs = integrated_brier_score(
            d, e, S,
            train_durations=np.asarray(all_train_dur, float),
            train_event_observed=np.asarray(all_train_obs, bool),
        )
        row = {"model": name, "n": len(g), "n_recovered": int(e.sum()),
               "n_censored": int((~e).sum()), "c_index": c,
               "c_index_ci_low": lo, "c_index_ci_high": hi,
               "p_one_sided": p_one_sided,
               "c_index_beats_chance": bool(np.isfinite(lo) and lo > 0.5),
               "integrated_brier_score": ibs["integrated_brier_score"]}
        row.update({f"brier_t{int(t)}": v for t, v in ibs["brier_by_time"].items()})
        row.update(uncensored_point_errors(d, e, p))
        metrics.append(row)

        cal = probability_calibration(d, e, 1.0 - S)
        cal.insert(0, "model", name)
        calib.append(cal)

    mt = pd.DataFrame(metrics).sort_values("c_index", ascending=False)
    # Holm across the Y3 survival family (protocol 3.4), a SECONDARY strict diagnostic
    # reported beside the single-comparison CI, never folded into it.
    from statsmodels.stats.multitest import multipletests
    _, p_holm, _, _ = multipletests(mt["p_one_sided"].fillna(1.0).to_numpy(),
                                    alpha=0.05, method="holm")
    mt["p_holm"] = p_holm
    mt["holm_significant"] = (p_holm < 0.05) & mt["c_index_beats_chance"]
    mt["verdict"] = np.where(mt["c_index_beats_chance"], "A - statistically supported",
                             np.where(mt["c_index"] > 0.5, "B - suggestive but uncertain",
                                      "C - unsupported"))
    save_frame(mt, f"recovery_grid_metrics{suffix}",
               "Concordance, integrated Brier and calibration per survival model." + (" Sensitivity run excluding events censored by a subsequent disaster." if suffix else ""))
    save_frame(pd.concat(calib, ignore_index=True),
               f"recovery_probability_calibration{suffix}",
               "Predicted against observed recovery probabilities." + (" Sensitivity run excluding events censored by a subsequent disaster." if suffix else ""))
    print(f"wrote recovery_grid_metrics.parquet ({len(mt)} models), recovery_probability_calibration.parquet")

    # recovery categories
    cat = recovery_categories(oof, episodes_all)
    save_frame(cat, f"recovery_category_metrics{suffix}",
               "Metrics for the pre-specified recovery category." + (" Sensitivity run excluding events censored by a subsequent disaster." if suffix else ""))
    print(f"wrote recovery_category_metrics.parquet ({len(cat)} rows)")


def recovery_categories(oof, episodes_all, threshold=20):
    """Pre-specified category #1: `recovery <= 20 trading days`, scored directly from each
    survival model's own P(T <= 20), no separate classifier, no threshold sweep.
    Rows censored BEFORE the threshold are dropped: their status at t=20 is genuinely
    unknowable, the same rule the existing `C3_recovers_in_90` label already applies.
    """
    col = f"P_T_le_{threshold}"
    rows = []
    for name, g in oof.groupby("model", sort=False):
        known = g["event_observed"].to_numpy(bool) | (g["duration"].to_numpy(float) > threshold)
        g = g[known]
        if len(g) < 8:
            continue
        label = (g["duration"].to_numpy(float) <= threshold).astype(int)
        if len(np.unique(label)) < 2:
            continue
        prob = g[col].to_numpy(float)
        pred = (prob >= 0.5).astype(int)
        cl = episodes_all[g["cohort_row"].to_numpy()]
        auc = roc_auc_score(label, prob)
        lo, hi = cluster_bootstrap_ci(
            lambda i: (roc_auc_score(label[i], prob[i])
                       if len(np.unique(label[i])) > 1 else np.nan), cl,
            random_state=RANDOM_STATE)
        rows.append({"category": f"recovery_le_{threshold}d", "model": name, "n": len(g),
                     "n_positive": int(label.sum()), "prevalence": float(label.mean()),
                     "roc_auc": float(auc), "auc_ci_low": lo, "auc_ci_high": hi,
                     "balanced_accuracy": float(balanced_accuracy_score(label, pred)),
                     "beats_chance": bool(np.isfinite(lo) and lo > 0.5
                                          and balanced_accuracy_score(label, pred) > 0.5)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
    print("\n" + "=" * 60)
    # T2: the same grid with the competing-event censored rows removed, so the two
    # treatments of informative censoring can be compared directly.
    main(exclude_competing=True)
