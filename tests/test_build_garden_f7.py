"""F7 dataset: the Garden's camera ring must obey the rasteriser's convention.

A camera rig that is wrong in a way that still renders is the expensive failure
mode: the GT comes out plausible and every downstream number is quietly
measured against the wrong views. The check that catches it is the one the
rasteriser itself enforces - the point every camera looks at must land in the
middle of the frame, at a positive depth, through `tsp.raster.project`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import build_garden_f7 as g

from tsp.raster import project

RES = (640, 480)
TARGET = np.array([1.75, 0.70, 0.13])


@pytest.mark.parametrize("cam", g.cameras(TARGET), ids=lambda c: c["view"])
def test_camera_looks_at_the_target(cam):
    u, v, zc = project(TARGET[None, :], cam, RES)
    assert zc[0] > 0, "target is behind the camera"
    assert abs(u[0] - RES[0] / 2) < 0.01
    assert abs(v[0] - RES[1] / 2) < 0.01


def test_cameras_are_distinct_and_at_the_ring_distance():
    cams = g.cameras(TARGET)
    assert len({tuple(np.round(c["location"], 3)) for c in cams}) == len(cams)
    for cam in cams:
        dist = float(np.linalg.norm(np.asarray(cam["location"]) - TARGET))
        assert abs(dist - g.VIEWS[0][2]) < 1e-5  # locations are rounded to 6 dp
        assert cam["lens"] == 28.0


def test_rigs_keep_the_two_rig_classes_and_are_deterministic():
    rigs = g.rigs(TARGET)
    assert [r["name"] for r in rigs] == ["A", "B"]
    assert {l["type"] for l in rigs[0]["lights"]} == {"SUN", "AREA"}
    assert {l["type"] for l in rigs[1]["lights"]} == {"SUN", "POINT"}
    # A and B must actually differ in condition, or the second rig measures nothing
    assert rigs[0]["lights"][0]["rotation_deg"] != rigs[1]["lights"][0]["rotation_deg"]
    assert g.rigs(TARGET) == rigs


def test_robust_frame_is_derived_from_the_capture(tmp_path, monkeypatch):
    """The robust frame must be derived from data, not tuned by hand."""
    if not Path(g.SRC).exists():
        pytest.skip("Room capture not distributed with this repo (data/ is gitignored)")
    target, span = g.robust_frame()
    half = float(np.linalg.norm(span) / 2.0)
    assert half > 1.0
    assert np.allclose(target, [1.747, 0.701, 0.129], atol=0.01)
