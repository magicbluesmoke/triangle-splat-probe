"""F9's authored albedo has to be deterministic and actually stratified.

The dataset is only evidence if a rerun paints the same colours: a random seed
that drifts would make "the solve recovered the authored albedo" unrepeatable.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "build_f9_twolight", ROOT / "scripts" / "build_f9_twolight.py"
)
f9 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f9)


def blobs(n=400, k=4, seed=7):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(k, 3)) * 6.0
    return np.vstack([c + rng.normal(scale=0.2, size=(n, 3)) for c in centers])


def test_assign_picks_the_nearest_centre():
    x = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [9.9, 0.1, 0.0]])
    c = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    labels, dist = f9.assign(x, c)
    assert labels.tolist() == [0, 1, 1]
    assert dist[0] == pytest.approx(0.0)


def test_kmeans_is_deterministic_and_uses_every_cluster():
    x = blobs()
    a = f9.kmeans(x, 4)
    b = f9.kmeans(x, 4)
    assert np.array_equal(a, b), "a rerun must paint the same faces"
    assert len(set(a.tolist())) == 4


def test_kmeans_separates_the_blobs_it_was_given():
    x = blobs()
    labels = f9.kmeans(x, 4)
    # each of the four source blobs must land in one label, not be split
    blocks = labels.reshape(4, -1)
    assert all(len(set(row.tolist())) == 1 for row in blocks)


def test_palette_is_rgb_and_distinct():
    assert len(f9.PALETTE) == f9.K == len({tuple(c) for c in f9.PALETTE})
    assert all(len(c) == 3 and all(0 <= v <= 255 for v in c) for c in f9.PALETTE)


def test_built_dataset_iff_present_is_well_formed():
    meta_path = ROOT / "data/f9_twolight/authored_albedo.json"
    if not meta_path.exists():
        pytest.skip("F9 dataset not built on this checkout")
    meta = json.loads(meta_path.read_text())
    assert meta["faces"] == 973048
    assert meta["clusters"] == 8
    assert meta["distinct_colours"] == 8
    assert sum(meta["cluster_faces"].values()) == meta["faces"]
    assert min(meta["cluster_faces"].values()) > 10_000, "a cluster nobody sees is not a material"
