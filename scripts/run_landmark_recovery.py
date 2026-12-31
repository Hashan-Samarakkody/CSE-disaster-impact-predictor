"""Landmark recovery analysis on the 51-event drawdown cohort (RC-01, RC-07).

Replaces scripts/run_recovery_survival_grid.py, whose 52-event cohort counted an event
overtaken before drawdown entry as a competing event and selected features by
concordance with penalizer 0.1.

Estimand: the cause-specific hazard of recovery before another qualifying disaster,
timed from drawdown entry (src/targets/landmark_recovery.py). Predictors are those
available at the prediction ORIGIN, which precedes the landmark.

Feature selection is by univariate Cox Wald statistic on the censored durations, inside
each training fold, as the dissertation states — not by a regression fitted to the raw
durations.

The Aalen-Johansen cumulative incidence is written to its own artifact and is NOT
scored by the IPCW Brier score: that score is a cause-specific net-survival quantity and
is not compatible with a cumulative-incidence probability (reviewer A5).

Writes: landmark_recovery_labels, landmark_recovery_predictions,
landmark_recovery_metrics, landmark_recovery_fold_support, landmark_recovery_aj_cif,
and the _excl_competing sensitivity.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.survival_metrics import (PROB_TIMES, cluster_bootstrap_ci,
                                             harrell_c_index, integrated_brier_score,
                                             probability_calibration,
                                             uncensored_point_errors)
from src.evaluation.verification import build_episode_ids
from src.models.survival_recovery import aalen_johansen_recovery, competing_risk_codes
from src.targets.landmark_recovery import build_landmark_labels
from src.training.walk_forward import (WalkForwardSplit, generate_walk_forward_splits,
                                       purge_horizon_overlap)
from src.utils.artifact_store import artifact_file, save_frame

RANDOM_STATE = 42
TRAIN_WINDOW, TEST_WINDOW, STEP = 30, 10, 10
CAP = 90.0
DURATION_EPS = 0.5
PENALIZER = 0.1
TIME_GRID = np.arange(0.0, CAP + 1.0, 1.0)
IBS_PRIMARY = np.array([10.0, 20.0, 30.0, 60.0, 90.0])   # 10-90, for comparability
IBS_SUPPLEMENTARY = np.array([10.0, 20.0, 30.0])         # 10-30, thin support above
COX_MIN_EVENTS = 12
COX_MAX_FEATURES = 5
BOOTSTRAP_B = 2000

warnings.filterwarnings("ignore")


def _median_from_curve(surv_grid):
    below = surv_grid <= 0.5
    out = np.full(surv_grid.shape[0], CAP)
    any_below = below.any(axis=1)
    out[any_below] = TIME_GRID[below[any_below].argmax(axis=1)]
    return out


def cox_wald_rank(X: pd.DataFrame, durations, observed) -> np.ndarray:
    """Rank features by |z| from a univariate Cox fit on the censored durations.

    A feature whose fit does not converge scores 0 and sorts last, which is the
    conservative outcome: it is never selected ahead of a feature that did converge.
    """
    from lifelines import CoxPHFitter
    from lifelines.exceptions import ConvergenceError

    d = np.asarray(durations, float) + DURATION_EPS
    e = np.asarray(observed, bool)
    scores = np.zeros(X.shape[1])
    for j, col in enumerate(X.columns):
        x = X[col].to_numpy(float)
        if not np.isfinite(x).all() or np.std(x) == 0:
            continue
        frame = pd.DataFrame({"x": (x - x.mean()) / x.std(),
                              "_duration": d, "_observed": e})
        try:
            fit = CoxPHFitter(penalizer=PENALIZER).fit(
                frame, duration_col="_duration", event_col="_observed")
            scores[j] = abs(float(fit.summary.loc["x", "z"]))
        except (ConvergenceError, np.linalg.LinAlgError, ValueError, KeyError):
            continue
    return X.columns.to_numpy()[np.argsort(scores)[::-1]]


def fit_aft(kind, X, durations, observed):
    from lifelines import LogNormalAFTFitter, WeibullAFTFitter
    from lifelines.exceptions import ConvergenceError

    fitter = (WeibullAFTFitter if kind == "weibull" else LogNormalAFTFitter)(
        penalizer=PENALIZER)
    df = pd.DataFrame(X).copy()
    df["_duration"] = np.asarray(durations, float) + DURATION_EPS
    df["_observed"] = np.asarray(observed, bool)
    if len(df) < 8 or df["_observed"].sum() < 4 or (~df["_observed"]).sum() < 1:
        return None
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
        return CoxPHFitter(penalizer=PENALIZER).fit(
            df, duration_col="_duration", event_col="_observed")
    except (ConvergenceError, np.linalg.LinAlgError, ValueError):
        return None


def _survival_on_grid(model, X):
    sf = model.predict_survival_function(X, times=TIME_GRID + DURATION_EPS)
    return np.clip(sf.to_numpy().T, 0.0, 1.0)


def km_curve(durations, observed, n_rows):
    from lifelines import KaplanMeierFitter

    km = KaplanMeierFitter().fit(np.asarray(durations, float) + DURATION_EPS,
                                 event_observed=np.asarray(observed, bool))
    s = np.atleast_1d(np.asarray(km.predict(TIME_GRID + DURATION_EPS), dtype=float))
    return np.tile(np.clip(s, 0.0, 1.0), (n_rows, 1))


def main(exclude_competing: bool = False) -> None:
    suffix = "_excl_competing" if exclude_competing else ""
    data = pd.read_parquet(artifact_file("dataset.parquet")).reset_index(drop=True)
    market = pd.read_parquet(artifact_file("market_feats.parquet"))
    feature_cols = json.loads(artifact_file("feature_spec.json").read_text())["FEATURE_COLS"]

    labels = build_landmark_labels(market, pd.to_datetime(data["event_date"]))
    if not exclude_competing:
        save_frame(labels, "landmark_recovery_labels",
                   "Landmark recovery labels timed from drawdown entry. 74 events; the "
                   "cohort excludes no-drawdown events and one event overtaken before "
                   "its own drawdown entry (dissertation Ch. 4.3).")
    print(labels["state"].value_counts().to_string())

    cohort_mask = labels["in_cohort"].to_numpy()
    if exclude_competing:
        cohort_mask &= (labels["state"] != "next_disaster").to_numpy()
        print(f"SENSITIVITY: dropping events ended by a subsequent disaster")

    dataset_row = np.flatnonzero(cohort_mask)
    cohort = labels.loc[dataset_row].reset_index(drop=True)
    X_all = data.loc[dataset_row, feature_cols].reset_index(drop=True)
    y = cohort["duration"].to_numpy(float)
    observed = cohort["event_observed"].to_numpy(bool)
    event_dates = pd.to_datetime(cohort["event_date"])
    codes = competing_risk_codes(observed, cohort["state"].replace(
        {"administrative_cap": "90_day_cap", "data_end": "data_end"}))

    print(f"\ncohort: {len(cohort)} events | {int(observed.sum())} recoveries | "
          f"{int((~observed).sum())} censored")

    # Folds are the study's walk-forward folds restricted to cohort members.
    in_cohort_position = {int(r): i for i, r in enumerate(dataset_row)}
    splits = list(generate_walk_forward_splits(len(data), TRAIN_WINDOW, TEST_WINDOW, STEP))

    label_end = pd.to_datetime(cohort["label_end_date"]).reset_index(drop=True)
    rows, support, all_train_d, all_train_e = [], [], [], []
    for fold_i, split in enumerate(splits):
        tr = np.array([in_cohort_position[r] for r in split.train_index
                       if r in in_cohort_position], dtype=int)
        te = np.array([in_cohort_position[r] for r in split.test_index
                       if r in in_cohort_position], dtype=int)
        # Purge training events whose recovery window reaches the first test origin.
        if len(tr) and len(te):
            purged = purge_horizon_overlap(
                WalkForwardSplit(tr, te), event_dates.reset_index(drop=True), label_end)
            tr = purged.train_index
        if len(tr) < 8 or len(te) == 0:
            print(f"  fold {fold_i}: skipped (train={len(tr)}, test={len(te)})")
            continue

        X_tr_raw, X_te_raw = X_all.loc[tr], X_all.loc[te]
        med = X_tr_raw.median(numeric_only=True)
        X_tr = X_tr_raw.fillna(med).fillna(0.0)
        X_te = X_te_raw.fillna(med).fillna(0.0)
        y_tr, e_tr = y[tr], observed[tr]
        all_train_d.extend(y_tr.tolist())
        all_train_e.extend(e_tr.tolist())

        def counts(idx):
            st = cohort.loc[idx, "state"]
            return (int((st == "recovered").sum()), int((st == "next_disaster").sum()),
                    int((st == "administrative_cap").sum()))
        tr_c, te_c = counts(tr), counts(te)
        support.append({"fold": fold_i, "n_train": len(tr), "n_test": len(te),
                        "train_recovered": tr_c[0], "train_next_disaster": tr_c[1],
                        "train_capped": tr_c[2], "test_recovered": te_c[0],
                        "test_next_disaster": te_c[1], "test_capped": te_c[2]})

        km_base = km_curve(y_tr, e_tr, len(te))
        preds = {"km_train_baseline": km_base}
        med_t = float(_median_from_curve(km_base[:1])[0])
        preds["train_median_baseline"] = np.tile(
            (TIME_GRID < med_t).astype(float), (len(te), 1))

        ranked = cox_wald_rank(X_tr, y_tr, e_tr)
        for k in (5, 10, 20):
            if k > len(feature_cols):
                continue
            cols = ranked[:k]
            Xs_tr, Xs_te = X_tr[cols], X_te[cols]
            for kind in ("weibull", "lognormal"):
                m = fit_aft(kind, Xs_tr, y_tr, e_tr)
                preds[f"aft_{kind}_k{k}"] = (_survival_on_grid(m, Xs_te)
                                             if m is not None else km_base.copy())
            if k <= COX_MAX_FEATURES:
                cox = fit_cox(Xs_tr, y_tr, e_tr)
                if cox is not None:
                    preds[f"cox_k{k}"] = _survival_on_grid(cox, Xs_te)

        for name, surv in preds.items():
            median = _median_from_curve(surv)
            for j, row in enumerate(te):
                # `row` indexes dataset.parquet, matching aspi_grid_predictions;
                # `cohort_row` indexes the landmark cohort.
                rec = {"fold": fold_i, "row": int(dataset_row[row]),
                       "cohort_row": int(row), "model": name,
                       "duration": float(y[row]), "event_observed": bool(observed[row]),
                       "state": cohort.loc[row, "state"],
                       "drawdown_session": float(cohort.loc[row, "drawdown_session"]),
                       "pred_median": float(median[j])}
                for t in PROB_TIMES:
                    rec[f"P_T_le_{int(t)}"] = 1.0 - float(
                        np.interp(t, TIME_GRID, surv[j]))
                rec["_surv"] = [float(v) for v in np.interp(PROB_TIMES, TIME_GRID, surv[j])]
                rows.append(rec)
        print(f"  fold {fold_i}: train={len(tr)} test={len(te)} models={len(preds)}",
              flush=True)

    oof = pd.DataFrame(rows)
    surv_mat = np.vstack(oof.pop("_surv").to_numpy())
    save_frame(oof, f"landmark_recovery_predictions{suffix}",
               "Out-of-fold landmark survival predictions, timed from drawdown entry.")
    save_frame(pd.DataFrame(support), f"landmark_recovery_fold_support{suffix}",
               "Per fold, training and test counts of recovered, next-disaster and "
               "capped spells (reviewer A5: fold support before any model ranking).")
    print(f"\nheld out: {oof['row'].nunique()} events, "
          f"{oof['model'].nunique()} specifications")

    # Aalen-Johansen: descriptive competing-risk baseline, reported on its own scale
    # and deliberately absent from the IPCW Brier comparison.
    # aalen_johansen_recovery returns 1 MINUS the cumulative incidence, so that it is
    # directly comparable with a survival curve. The artifact stores the incidence
    # itself, which is the quantity its name promises.
    aj = aalen_johansen_recovery(y, codes, TIME_GRID)
    save_frame(pd.DataFrame({"t": TIME_GRID,
                             "cumulative_incidence": 1.0 - aj,
                             "net_survival_scale": aj}),
               f"landmark_recovery_aj_cif{suffix}",
               "Aalen-Johansen cumulative incidence of recovery before another "
               "qualifying disaster, whole cohort. Descriptive: a cumulative-incidence "
               "probability is NOT scored against net-survival outcomes by the IPCW "
               "Brier score (reviewer A5).")

    episodes = build_episode_ids(event_dates.to_numpy())
    metrics, calib = [], []
    for name, g in oof.groupby("model", sort=False):
        mask = (oof["model"] == name).to_numpy()
        S = surv_mat[mask]
        d_, e_ = g["duration"].to_numpy(float), g["event_observed"].to_numpy(bool)
        p_ = g["pred_median"].to_numpy(float)
        cl = episodes[g["cohort_row"].to_numpy()]

        c = harrell_c_index(d_, e_, p_)
        lo, hi, draws = cluster_bootstrap_ci(
            lambda i: harrell_c_index(d_[i], e_[i], p_[i]), cl,
            random_state=RANDOM_STATE, return_draws=True)
        train_d = np.asarray(all_train_d, float)
        train_e = np.asarray(all_train_e, bool)
        row = {"model": name, "n": len(g), "n_recovered": int(e_.sum()),
               "n_censored": int((~e_).sum()), "c_index": c,
               "c_index_ci_low": lo, "c_index_ci_high": hi,
               "p_one_sided": float(np.mean(draws <= 0.5)) if len(draws) >= 100 else np.nan,
               "c_index_beats_chance": bool(np.isfinite(lo) and lo > 0.5)}
        for label, times in (("ibs_10_90", IBS_PRIMARY), ("ibs_10_30", IBS_SUPPLEMENTARY)):
            cols = [list(PROB_TIMES).index(t) for t in times]
            out = integrated_brier_score(d_, e_, S[:, cols], times=times,
                                         train_durations=train_d,
                                         train_event_observed=train_e,
                                         allow_missing_weights=True)
            row[label] = out["integrated_brier_score"]
            row[f"{label}_n_dropped"] = int(sum(out["n_dropped"].values()))
            if label == "ibs_10_90":
                # Per-time Brier curve and effective counts (reviewer A5).
                for t, v in out["brier_by_time"].items():
                    row[f"brier_t{int(t)}"] = v
                for t, v in out["n_contributing"].items():
                    row[f"n_at_risk_t{int(t)}"] = int(v)
        # Point-error diagnostics on the uncensored spells only; reported beside the
        # censoring-aware scores, never in place of them.
        row.update(uncensored_point_errors(d_, e_, p_))
        metrics.append(row)

        cal = probability_calibration(d_, e_, 1.0 - S)
        cal.insert(0, "model", name)
        calib.append(cal)

    mt = pd.DataFrame(metrics).sort_values("c_index", ascending=False)
    from statsmodels.stats.multitest import multipletests
    models_only = mt["model"].str.startswith(("aft_", "cox_"))
    p_holm = np.ones(len(mt))
    p_holm[models_only.to_numpy()] = multipletests(
        mt.loc[models_only, "p_one_sided"].fillna(1.0).to_numpy(), method="holm")[1]
    mt["p_holm"] = p_holm
    mt["in_holm_family"] = models_only.to_numpy()
    mt["holm_significant"] = (mt["p_holm"] < 0.05) & mt["c_index_beats_chance"]
    mt["verdict"] = np.where(
        mt["c_index_beats_chance"], "A - statistically supported",
        np.where(mt["c_index"] > 0.5, "B - suggestive but uncertain", "C - unsupported"))

    save_frame(mt, f"landmark_recovery_metrics{suffix}",
               "Concordance and integrated Brier (10-90 primary, 10-30 supplementary) "
               "per landmark specification. Aalen-Johansen is excluded: see "
               "landmark_recovery_aj_cif.")
    save_frame(pd.concat(calib, ignore_index=True),
               f"landmark_recovery_calibration{suffix}",
               "Predicted against Kaplan-Meier observed recovery probabilities, held out.")
    save_frame(recovery_categories(oof, episodes),
               f"landmark_recovery_category_metrics{suffix}",
               "Pre-specified category 'recovery within 20 sessions of drawdown entry', "
               "scored from each model's own P(T <= 20). Spells censored before the "
               "threshold are dropped: their status at t = 20 is unknowable.")
    print(mt[["model", "n", "c_index", "ibs_10_90", "ibs_10_30", "p_holm"]]
          .to_string(index=False))


def recovery_categories(oof: pd.DataFrame, episodes: np.ndarray,
                        threshold: int = 20) -> pd.DataFrame:
    """Category #1: recovery within `threshold` sessions, from each model's P(T <= t).

    No separate classifier and no threshold sweep. Rows censored BEFORE the threshold
    are dropped, the same rule the C3_recovers_in_90 label already applies.
    """
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score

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
        cl = episodes[g["cohort_row"].to_numpy()]
        lo, hi = cluster_bootstrap_ci(
            lambda i: (roc_auc_score(label[i], prob[i])
                       if len(np.unique(label[i])) > 1 else np.nan), cl,
            random_state=RANDOM_STATE)
        pred = (prob >= 0.5).astype(int)
        rows.append({"category": f"recovery_le_{threshold}d", "model": name,
                     "n": len(g), "n_positive": int(label.sum()),
                     "prevalence": float(label.mean()),
                     "roc_auc": float(roc_auc_score(label, prob)),
                     "auc_ci_low": lo, "auc_ci_high": hi,
                     "balanced_accuracy": float(balanced_accuracy_score(label, pred)),
                     "beats_chance": bool(np.isfinite(lo) and lo > 0.5
                                          and balanced_accuracy_score(label, pred) > 0.5)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
    print("\n" + "=" * 60)
    main(exclude_competing=True)
