# Superseded artifacts

Outputs kept, unchanged, from analyses that a later definition replaced. Nothing here
is read by live code or by the manuscript. They are retained so that a reader can see
what changed and why, rather than only that something changed.

## `2026-12-22_landmark52/` — the 52-event landmark grid

Produced by the former `scripts/run_recovery_survival_grid.py` (now in
`scripts/superseded/`). Superseded on 2026-12-30 by
`scripts/run_landmark_recovery.py`.

Two differences, both of which change the estimand rather than merely its estimate:

1. **Cohort.** This grid counted an event overtaken by the next qualifying disaster
   *before* its own drawdown entry as a competing-event censoring. The dissertation
   (Ch. 4.3) excludes such an event from the cohort, because no part of its recovery is
   attributable to it. That is the single event separating 52 from 51, and it is
   event 49 (2019-11-29), whose next qualifying disaster arrives at session 2 against a
   drawdown entry at session 5.

2. **Feature selection.** This grid ranked features by univariate concordance on the
   raw censored durations with `penalizer=0.1`. The replacement ranks by univariate Cox
   Wald statistic, which is what the dissertation describes and which is censoring-aware
   by construction.

Measured effect of the cohort difference on the reported held-out metrics, with the
models held fixed: **none** — ΔC and ΔIBS are 0.0000 to four decimal places across all
nine specifications. Event 49 is censored at session 2, so it is neither a recovery nor
at risk at the first evaluation time (t = 10), and therefore contributes no comparable
pair to Harrell's C and no IPCW weight to any Brier term. See
`scripts/check_landmark_cohort_rule.py`. That measurement holds the models fixed; the
event does also enter the training folds, so the refitted effect is not identically
zero.

Replacement artifacts carry the `landmark_recovery_` prefix.
