"""F2 dataset builder: the camera ring and rigs must be readable by the model.

These are the checks that would have caught F1's first synthetic layout, where
13 of 24 cameras stood outside the room and filmed exterior walls: every camera
must be inside the capture's span, and its stored euler must actually point at
the target the ring is built around.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from tsp.raster import euler_xyz
from tsp.shade import parse_lights

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location(
        "build_room_f2", ROOT / "scripts/build_room_f2.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sixteen_unique_views_inside_the_room() -> None:
    m = _mod()
    cams = m.cameras()
    assert len(cams) == 16
    assert len({c["view"] for c in cams}) == 16
    target = np.asarray(m.TARGET)
    for c in cams:
        loc = np.asarray(c["location"])
        # the room is ~19 units across, so any camera further than 10 units
        # from the centre is outside a wall
        assert np.linalg.norm(loc - target) < 10.0
        assert c["lens"] == pytest.approx(28.0)


def test_stored_euler_points_at_the_target() -> None:
    m = _mod()
    target = np.asarray(m.TARGET)
    for c in m.cameras():
        R = euler_xyz(np.asarray(c["rotation_euler"]))
        forward = -R[:, 2]  # camera looks down -Z
        want = target - np.asarray(c["location"])
        want /= np.linalg.norm(want)
        assert float(forward @ want) > 0.999


def test_rigs_parse_and_are_area_only() -> None:
    m = _mod()
    rigs = {r["name"]: r for r in m.rigs()}
    assert set(rigs) == {"A", "B"}
    for rig in rigs.values():
        lights = parse_lights(rig)
        assert lights, "a rig with no lights would render black"
        assert all(lt["kind"] == "AREA" for lt in lights)
        assert all(lt["power"] > 0 for lt in lights)


def test_rig_a_and_b_are_actually_different() -> None:
    """A held-out rig that is a copy of the training rig measures nothing."""
    m = _mod()
    a, b = m.rigs()
    pos_a = [lt["location"] for lt in a["lights"]]
    pos_b = [lt["location"] for lt in b["lights"]]
    assert pos_a != pos_b


def test_builder_is_deterministic() -> None:
    m = _mod()
    assert m.cameras() == m.cameras()
    assert m.rigs() == m.rigs()
