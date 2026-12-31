"""RC-03: the release hash set must verify against the tree it describes.

The manifest used to list a hash of itself, taken before the file was written, so that
one entry could never verify and any re-verification would report a false mismatch.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "artifacts" / "results" / "r7_output_hashes.json"
REL = "artifacts/results/r7_output_hashes.json"


@pytest.fixture(scope="module")
def manifest() -> dict:
    if not MANIFEST.exists():
        pytest.skip("run `python -m scripts.hash_outputs` first")
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def test_manifest_does_not_hash_itself(manifest):
    assert REL not in manifest["artifacts"], (
        "a hash of the manifest recorded inside the manifest can never verify")


def test_every_recorded_artifact_rehashes(manifest):
    mismatched, missing = [], []
    for rel, meta in manifest["artifacts"].items():
        path = ROOT / rel
        if not path.exists():
            missing.append(rel)
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            mismatched.append(rel)
    assert not missing, f"recorded but absent: {missing[:5]}"
    assert not mismatched, f"hash differs from the recorded value: {mismatched[:5]}"


def test_count_matches_the_entries(manifest):
    assert manifest["n_artifacts"] == len(manifest["artifacts"])
