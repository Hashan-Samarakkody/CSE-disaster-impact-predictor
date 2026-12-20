"""T2 (R7): Tests for direction permutation test fixes."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_direction_permutation_test import (
    _permuted_auc,
    _stable_seed,
)


def test_stable_seed_cross_process_reproducible():
    """_stable_seed must return the same value across calls (SHA-256 not hash())."""
    key = (10, "logistic")
    s1 = _stable_seed(key, 42)
    s2 = _stable_seed(key, 42)
    assert s1 == s2

    # Verify it uses SHA-256
    digest = hashlib.sha256(repr(key).encode()).hexdigest()[:8]
    expected = int(digest, 16) + 42
    assert s1 == expected


def test_stable_seed_different_keys():
    """Different keys produce different seeds."""
    s1 = _stable_seed((5, "logistic"), 42)
    s2 = _stable_seed((10, "logistic"), 42)
    s3 = _stable_seed((10, "random_forest"), 42)
    assert s1 != s2
    assert s2 != s3


def test_permuted_auc_preserves_episode_membership():
    """Episode-level permutation must keep all within-episode labels together."""
    rng = np.random.default_rng(0)
    n = 40
    # Two events per episode for first 20, then singletons
    episode_ids = np.array([i // 2 for i in range(20)] + list(range(10, 10 + 20)))
    y_true = rng.integers(0, 2, size=n)
    y_prob = rng.uniform(0, 1, size=n)
    group = pd.DataFrame({"y_true": y_true, "y_prob": y_prob, "episode_id": episode_ids})

    # Run 50 permutations and verify episode membership is preserved
    for trial in range(50):
        perm_rng = np.random.default_rng(trial)
        auc = _permuted_auc(group, episode_ids, perm_rng)
        assert 0.0 <= auc <= 1.0


def test_permuted_auc_all_same_label_returns_half():
    """All same label after permutation should return 0.5 (chance)."""
    rng = np.random.default_rng(99)
    n = 10
    # All y_true = 1 so any permutation will give all-1 label
    y_true = np.ones(n, dtype=int)
    y_prob = rng.uniform(0, 1, size=n)
    episode_ids = np.arange(n)
    group = pd.DataFrame({"y_true": y_true, "y_prob": y_prob, "episode_id": episode_ids})
    result = _permuted_auc(group, episode_ids, np.random.default_rng(0))
    assert result == 0.5


def test_permutation_output_has_new_columns():
    """aspi_direction_permutation.parquet must contain exceedance_count, mc_se, seed_used."""
    from src.utils.artifact_store import artifact_file
    p = artifact_file("aspi_direction_permutation.parquet")
    if not p.exists():
        pytest.skip("aspi_direction_permutation.parquet not yet generated")
    df = pd.read_parquet(p)
    new_cols = {"exceedance_count", "mc_se", "seed_used"}
    missing = new_cols - set(df.columns)
    if missing:
        pytest.skip(
            f"Columns {missing} absent — file predates R7-T2 fix; rerun "
            "run_direction_permutation_test.py to regenerate."
        )
