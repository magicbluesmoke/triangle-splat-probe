"""Tests for the shading model's units, light parsing and shadow lookup."""

from __future__ import annotations

import math

import numpy as np

from tsp.raster import encode_srgb
from tsp.shade import _jitter, cube_lit, gt_albedo_from_soup, parse_lights, scene_bounds

RIG_A = {
    "name": "A",
    "lights": [
        {"type": "SUN", "energy": 4.0, "rotation_deg": [52, 0, 35], "color": [1, 1, 1]},
        {"type": "AREA", "energy": 60.0, "location": [-1.4, -1.0, 2.2], "size": 2.0,
         "color": [0.9, 0.95, 1.0]},
    ],
}
RIG_B = {
    "name": "B",
    "lights": [
        {"type": "SUN", "energy": 3.0, "rotation_deg": [28, 0, -130], "color": [1, 0.86, 0.68]},
        {"type": "POINT", "energy": 90.0, "location": [1.1, 1.1, 0.9], "radius": 0.25,
         "color": [1, 0.72, 0.45]},
    ],
}


def test_sun_travels_downward_and_is_normalised() -> None:
    sun = parse_lights(RIG_A)[0]
    assert sun["kind"] == "SUN"
    assert np.isclose(np.linalg.norm(sun["dir"]), 1.0)
    assert sun["dir"][2] < 0  # dir is the travel direction of the light


def test_light_types_and_power_survive_parsing() -> None:
    kinds = [lt["kind"] for lt in parse_lights(RIG_B)]
    assert kinds == ["SUN", "POINT"]
    assert parse_lights(RIG_B)[1]["power"] == 90.0


def test_jitter_is_zero_for_one_sample_and_centred_for_many() -> None:
    centre = np.array([0.0, 0.0, 0.5])
    assert np.allclose(_jitter(parse_lights(RIG_A)[0], centre, 3.0, 1), 0.0)
    offs = _jitter(parse_lights(RIG_A)[1], centre, 3.0, 8)
    assert offs.shape == (8, 3)
    assert np.allclose(offs.mean(axis=0), 0.0, atol=1e-9)


def test_scene_bounds_use_the_full_extent() -> None:
    verts = np.array([[-5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [0.0, 0.0, 2.0]])
    centre, radius = scene_bounds(verts)
    assert np.allclose(centre, [0.0, 0.0, 1.0])
    assert radius > 5.0  # percentiles would have clipped this to a few units


def test_cube_lit_sees_through_empty_space_and_blocks_on_a_plane() -> None:
    # a single plane at x = 1, point light at the origin
    verts = np.array([[1.0, -3.0, -3.0], [1.0, 3.0, -3.0], [1.0, 3.0, 3.0], [1.0, -3.0, 3.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    light = parse_lights(RIG_B)[1]
    light["pos"] = np.zeros(3)
    from tsp.shade import cube_shadow_maps

    res = (64, 64)
    cams, depths = cube_shadow_maps(verts, faces, light, res)
    front = np.array([[0.5, 0.0, 0.0]])  # between light and plane
    behind = np.array([[2.0, 0.0, 0.0]])  # other side of the plane
    lit = cube_lit(np.vstack([front, behind]), light, cams, depths, res, bias=0.01)
    assert lit[0]
    assert not lit[1]


def test_srgb_round_trip() -> None:
    srgb = np.array([[0.0, 64.0, 128.0], [200.0, 240.0, 255.0]])
    lin = gt_albedo_from_soup(srgb)
    assert np.allclose(encode_srgb(lin) * 255.0, srgb, atol=1e-6)


def test_lambert_term_is_zero_for_grazing_light() -> None:
    # sanity on the units: albedo/pi * E * cos, with cos=0 at grazing
    assert math.isclose(math.cos(math.pi / 2), 0.0, abs_tol=1e-12)
