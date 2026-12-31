"""Single entry point: run the full R7 pipeline in declared order.

Usage:
    python -m scripts.run_all [--force] [--skip STAGE ...]

Stages (in order):
    1  run_aspi_return_grid        skipped if artifact exists unless --force
    2  build_prediction_ledger
    3  build_direction_predictions
    4  run_direction_permutation_test
    5  run_landmark_recovery         51-event cohort; replaced run_recovery_survival_grid
    6  placebo_randomization_test
    7  compute_label_overlap
    8  build_final_tables
    9  make_r7_figures               reference, net-recovery and calibration figures
   10  verify_r7_numbers             identical event sets; ledger-grid reconciliation
   11  verify_reported_numbers

Fail-closed: any stage failure aborts the run and exits non-zero.
Logs: artifacts/logs/run_all_<timestamp>.txt and run_all_latest.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "artifacts" / "logs"
GRID_ARTIFACT = ROOT / "artifacts" / "tables" / "aspi_grid_predictions.parquet"

STAGES = [
    "run_aspi_return_grid",
    "build_prediction_ledger",
    "build_direction_predictions",
    "run_direction_permutation_test",
    "run_landmark_recovery",
    "placebo_randomization_test",
    "compute_label_overlap",
    "build_final_tables",
    "make_r7_figures",
    "verify_r7_numbers",
    "verify_reported_numbers",
]


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return "unknown"


def _run_stage(name: str, log_fh) -> dict:
    t0 = time.monotonic()
    cmd = [sys.executable, "-m", f"scripts.{name}"]
    print(f"  running: {' '.join(cmd)}", flush=True)
    result = subprocess.run(
        cmd, cwd=ROOT, capture_output=True, text=True
    )
    elapsed = time.monotonic() - t0
    stdout = result.stdout.strip()
    stderr = result.stderr.strip()
    if stdout:
        for line in stdout.splitlines():
            print(f"    {line}", flush=True)
            log_fh.write(f"    {line}\n")
    if stderr:
        for line in stderr.splitlines():
            print(f"    STDERR: {line}", flush=True)
            log_fh.write(f"    STDERR: {line}\n")
    status = "ok" if result.returncode == 0 else "FAILED"
    return {"name": name, "status": status, "seconds": round(elapsed, 1),
            "returncode": result.returncode}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the full R7 pipeline.")
    ap.add_argument("--force", action="store_true",
                    help="Re-run return grid even if artifact already exists.")
    ap.add_argument("--skip", metavar="STAGE", action="append", default=[],
                    help="Stage name(s) to skip (repeatable).")
    args = ap.parse_args(argv)

    skip_set = set(args.skip)
    unknown = skip_set - set(STAGES)
    if unknown:
        print(f"ERROR: unknown stage(s): {unknown}", flush=True)
        sys.exit(1)

    LOGS.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS / f"run_all_{ts}.txt"
    latest_path = LOGS / "run_all_latest.json"
    commit = _git_commit()

    print(f"\n=== run_all.py  commit={commit}  {ts} ===", flush=True)

    results = []
    with open(log_path, "w", encoding="utf-8") as log_fh:
        log_fh.write(f"run_all  commit={commit}  started={ts}\n\n")

        for i, stage in enumerate(STAGES, 1):
            label = f"[STAGE {i}/{len(STAGES)}] {stage}"

            # Stage 1 skip logic
            if stage == "run_aspi_return_grid" and not args.force and GRID_ARTIFACT.exists():
                msg = f"{label} ... SKIPPED (artifact exists; use --force to rerun)"
                print(msg, flush=True)
                log_fh.write(msg + "\n")
                results.append({"name": stage, "status": "skipped", "seconds": 0.0})
                continue

            if stage in skip_set:
                msg = f"{label} ... SKIPPED (--skip)"
                print(msg, flush=True)
                log_fh.write(msg + "\n")
                results.append({"name": stage, "status": "skipped", "seconds": 0.0})
                continue

            print(f"{label} ...", flush=True)
            log_fh.write(f"\n{label}\n")
            info = _run_stage(stage, log_fh)
            results.append(info)

            if info["status"] == "FAILED":
                msg = (f"\nFATAL: stage '{stage}' failed (exit {info['returncode']}).\n"
                       f"Log: {log_path}")
                print(msg, flush=True)
                log_fh.write(msg + "\n")
                _write_summary(log_fh, results)
                _save_latest(latest_path, ts, commit, results, "FAILED")
                sys.exit(1)

            msg = f"{label} ... done ({info['seconds']}s)"
            print(msg, flush=True)
            log_fh.write(msg + "\n")

        _write_summary(log_fh, results)

    _save_latest(latest_path, ts, commit, results, "ok")
    print(f"\nLog: {log_path}", flush=True)
    print(f"Latest: {latest_path}", flush=True)


def _write_summary(log_fh, results):
    lines = ["\n=== Stage summary ===",
             f"{'Stage':<40} {'Status':<10} {'Time':>8}"]
    for r in results:
        lines.append(f"{r['name']:<40} {r['status']:<10} {r['seconds']:>7.1f}s")
    text = "\n".join(lines)
    print(text, flush=True)
    log_fh.write(text + "\n")


def _save_latest(path, ts, commit, results, overall):
    payload = {
        "timestamp": ts,
        "git_commit": commit,
        "overall_status": overall,
        "stages": results,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
