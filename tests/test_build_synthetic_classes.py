"""The second synthetic class (F7) must be a different geometry class, not a copy.

The builder itself needs Blender, so these tests read the built dataset when it
exists and check the pure-Python description otherwise. `data/` is not tracked:
on a fresh checkout the dataset tests skip, and the class table still pins the
thing that would silently go wrong — a second class that is the room again.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "src"))  # build_synthetic imports tsp.off_io

CLASSES = None
try:  # build_synthetic imports bpy at module level
    import types

    if "bpy" not in sys.modules:
        sys.modules["bpy"] = types.ModuleType("bpy")  # top-level code never calls it
    if "mathutils" not in sys.modules:
        mu = types.ModuleType("mathutils")
        mu.Vector = object  # imported by name at module level; never called by CLASSES
        sys.modules["mathutils"] = mu
    import build_synthetic as bs

    CLASSES = bs.CLASSES
except ImportError:  # pragma: no cover - only if the stub itself cannot be made
    CLASSES = None  # the dataset tests below still run

HALL = ROOT / "data" / "f7_hall"
needs_hall = pytest.mark.skipif(
    not (HALL / "scene.npz").exists(), reason="data/f7_hall not built (data/ is untracked)"
)


def test_class_table_is_declared_when_bpy_is_available():
    if CLASSES is None:
        pytest.skip("bpy not importable outside Blender")
    assert set(CLASSES) >= {"room", "hall"}
    room, hall = CLASSES["room"], CLASSES["hall"]
    assert hall["w"] != room["w"], "a second class must differ in extent"
    assert max(hall.values()) / min(hall.values()) > 2.0, "the hall should be a long space, not a cube"


@needs_hall
def test_hall_frame_records_its_class_and_camera_anchor():
    frame = json.loads((HALL / "frame.json").read_text())
    assert frame["class"] == "hall"
    assert frame["dims"]["w"] == pytest.approx(12.0)
    assert frame["camera_target_z"] == pytest.approx(frame["dims"]["h"] * 0.35)


@needs_hall
def test_hall_cameras_stay_inside_the_open_set():
    cams = json.loads((HALL / "cameras.json").read_text())
    frame = json.loads((HALL / "frame.json").read_text())
    w, d = frame["dims"]["w"], frame["dims"]["d"]
    assert len(cams) == 24
    for c in cams:
        loc = np.asarray(c["location"], dtype=float)
        # ring radius == d/2 keeps every camera in front of the back wall;
        # a camera behind it would film the exterior and still render
        assert loc[1] <= d / 2.0 + 1e-9, f"{c['view']} is behind the back wall"
        assert abs(loc[0]) <= w / 2.0 + 1e-9, f"{c['view']} is outside the side wall"


@needs_hall
def test_hall_is_a_different_topology_class_than_the_room():
    hall = np.load(HALL / "scene.npz")
    room_path = ROOT / "data" / "gt24_flat" / "scene.npz"
    if not room_path.exists():
        pytest.skip("room dataset absent")
    room = np.load(room_path)
    assert len(hall["faces"]) != len(room["faces"])
    # cylinders next to flat walls: the hall's face-area spread must be wider
    def area_spread(f: np.lib.npyio.NpzFile) -> float:
        v = np.asarray(f["verts"], dtype=float)
        t = v[np.asarray(f["faces"])]
        a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        return float(np.percentile(a, 95) / np.percentile(a, 5))

    assert area_spread(hall) != pytest.approx(area_spread(room), rel=0.05)
