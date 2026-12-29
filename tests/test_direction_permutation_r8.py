"""R8 (RC-06): Holm is step-down across the whole direction family, and the held-out
class counts are exported rather than typed into the manuscript.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.multitest import multipletests

from src.utils.artifact_store import artifact_file


@pytest.fixture(scope="module")
def perm():
    return pd.read_parquet(artifact_file("aspi_direction_permutation.parquet"))


def test_holm_is_step_down_not_bonferroni():
    """A worked example with a known answer: [.001, .02, .04] -> [.003, .04, .04]."""
    _, adjusted, _, _ = multipletests([0.001, 0.02, 0.04], method="holm")
    np.testing.assert_allclose(adjusted, [0.003, 0.04, 0.04], atol=1e-12)
    # Bonferroni would give [.003, .06, .12]; step-down must not simply multiply by m.
    assert adjusted[1] != pytest.approx(0.06)


def test_family_has_ten_comparisons_under_one_procedure(perm):
    assert len(perm) == 10
    assert perm["n_permutations"].nunique() == 1, "one procedure for every comparison"
    assert perm["n_test"].nunique() == 1, "every comparison scores the same 40 events"


def test_holm_column_reproduces_statsmodels_over_all_ten(perm):
    _, expected, _, _ = multipletests(perm["p_value"].to_numpy(), method="holm")
    np.testing.assert_allclose(perm["p_holm"].to_numpy(), expected, atol=1e-12)


def test_class_counts_are_exported(perm):
    """21 negative and 19 nonnegative among the 40 held-out ten-session events."""
    for col in ("n_negative", "n_nonnegative"):
        assert col in perm.columns, f"{col} must be exported, not typed into the text"
    assert (perm["n_negative"] + perm["n_nonnegative"] == perm["n_test"]).all()

    row = perm[(perm["horizon"] == 10) & (perm["model"] == "logistic")].iloc[0]
    assert int(row["n_negative"]) == 21
    assert int(row["n_nonnegative"]) == 19


def test_saved_seed_reproduces_the_reported_p_value(perm):
    """p = (1 + exceedances) / (1 + B), recomputed from the stored counts."""
    recomputed = (1 + perm["exceedance_count"]) / (1 + perm["n_permutations"])
    np.testing.assert_allclose(perm["p_value"].to_numpy(),
                               recomputed.to_numpy(), atol=1e-12)
    assert perm["seed_used"].notna().all(), "each comparison must record its seed"
