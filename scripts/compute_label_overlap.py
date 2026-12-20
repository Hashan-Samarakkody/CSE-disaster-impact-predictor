"""Compute label-window overlap connected components for Y1 (5-session, 10-session)
and Y3 (recovery) outcomes. Writes artifacts/tables/r7_label_overlap.csv.

An overlap graph has one node per held-out event (fold test rows, 40 events).
Two events are connected if their label windows [event_date, end_date] overlap.
Connected components identify groups of events that cannot appear independently
in the same train/test split without label leakage.

This is a diagnostic only — it does not change the model or labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.artifact_store import artifact_file, save_frame

TRAIN_WINDOW = 30  # held-out events are rows 30-69 (folds 0-3, test windows)
N_HELD_OUT = 40


def _connected_components(n: int, edges: list[tuple[int, int]]) -> list[int]:
    """Union-find connected component labels for n nodes."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        pa, pb = find(a), find(b)
        if pa != pb:
            parent[pa] = pb

    for a, b in edges:
        union(a, b)

    # Normalize labels
    label_map = {}
    labels = []
    for i in range(n):
        root = find(i)
        if root not in label_map:
            label_map[root] = len(label_map)
        labels.append(label_map[root])
    return labels


def _overlap_stats(event_dates: pd.Series, end_dates: pd.Series,
                   col_name: str) -> dict:
    """Compute connected components for label windows among held-out events."""
    held_out = slice(TRAIN_WINDOW, TRAIN_WINDOW + N_HELD_OUT)
    starts = pd.to_datetime(event_dates.iloc[held_out]).to_numpy()
    ends = pd.to_datetime(end_dates.iloc[held_out]).to_numpy()

    n = len(starts)
    valid = np.isfinite(ends.astype("float64"))  # NaT → False

    edges = []
    for i in range(n):
        if not valid[i]:
            continue
        for j in range(i + 1, n):
            if not valid[j]:
                continue
            # Overlap: [s_i, e_i] ∩ [s_j, e_j] non-empty
            if starts[i] <= ends[j] and starts[j] <= ends[i]:
                edges.append((i, j))

    labels = _connected_components(n, edges)
    n_components = len(set(labels))
    sizes = pd.Series(labels).value_counts()
    largest = int(sizes.max()) if len(sizes) else 0

    return {
        "endpoint": col_name,
        "n": n,
        "connected_components": n_components,
        "largest_component": largest,
        "n_overlap_edges": len(edges),
    }


def main():
    ds = pd.read_parquet(artifact_file("dataset.parquet"))
    event_dates = ds["event_date"]

    endpoints = {
        "Y1_horizon_end_date": "Y1_horizon_end_date",    # 5-session
        "Y1_10D_horizon_end_date": "Y1_10D_horizon_end_date",  # 10-session
        "Y3_label_end_date": "Y3_label_end_date",        # recovery
    }

    rows = []
    for col, label in endpoints.items():
        if col not in ds.columns:
            print(f"  skipping {col} (not in dataset)")
            continue
        stats = _overlap_stats(event_dates, ds[col], label)
        rows.append(stats)
        print(f"{label}: {stats['n']} events, {stats['connected_components']} components, "
              f"largest={stats['largest_component']}, edges={stats['n_overlap_edges']}")

    result = pd.DataFrame(rows)
    save_frame(result, "r7_label_overlap",
               "Label-window overlap connected components for held-out events (R7-T8). "
               "Diagnostic only — does not change models or labels. "
               f"Held-out = rows {TRAIN_WINDOW} to {TRAIN_WINDOW + N_HELD_OUT - 1}.")
    print(f"\nSaved r7_label_overlap.parquet ({len(result)} rows)")
    return result


if __name__ == "__main__":
    main()
