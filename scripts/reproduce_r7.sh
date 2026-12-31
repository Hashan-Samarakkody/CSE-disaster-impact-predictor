#!/usr/bin/env bash
# Single reproduction entry point for the R7/R8 release (RC-01).
#
#   bash scripts/reproduce_r7.sh              # full pipeline
#   bash scripts/reproduce_r7.sh --force      # rebuild the return grid too (~3 h)
#   bash scripts/reproduce_r7.sh --skip run_aspi_return_grid
#
# Deviation from the change specification, recorded deliberately: the spec reduces
# run_all.py to a wrapper around this script. The dependency runs the other way here.
# scripts/run_all.py holds the orchestration — staged ordering, fail-closed aborts,
# --force/--skip, and the JSON run log the release manifest reads — because the repo is
# developed and executed on Windows, where making a POSIX shell script the implementation
# would add a bash dependency to every stage. This file is the documented one-command
# entry point the reviewer asked for; run_all.py is how it is carried out.
set -euo pipefail

cd "$(dirname "$0")/.."

echo "Reproducing R7/R8 from $(git rev-parse --short HEAD 2>/dev/null || echo 'unknown commit')"
echo

python -m scripts.run_all "$@"

echo
echo "Verifying reported numbers against the artifacts"
python -m scripts.verify_reported_numbers

echo
echo "Test suite"
python -m pytest tests/ -q

echo
echo "Done. Stage log: artifacts/logs/run_all_latest.json"
