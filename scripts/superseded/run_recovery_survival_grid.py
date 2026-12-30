"""SUPERSEDED (R8, RC-01). Do not run.

The 52-event landmark grid. It counted an event overtaken by the next qualifying
disaster BEFORE its own drawdown entry as a competing event rather than excluding it
from the cohort, and it selected features by univariate concordance on the raw censored
durations with penalizer 0.1.

Superseded by scripts/run_landmark_recovery.py, which applies the cohort rule the
dissertation states in Chapter 4.3 (giving 51 events) and selects by univariate Cox
Wald statistic.

Its outputs are kept, unchanged, under
artifacts/superseded/2026-12-22_landmark52/ for comparison.
"""
import sys

MESSAGE = __doc__.strip()

if __name__ == "__main__":
    sys.exit(MESSAGE)
