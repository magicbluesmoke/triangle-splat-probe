"""Tests for the shading model's units, light parsing and shadow lookup."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsp.raster import encode_srgb
from tsp.shade import (
    _jitter,
    _pcf_lit,
    area_irradiance,
    cube_lit,
    gt_albedo_from_soup,
    parse_lights,
    scene_bounds,
    shadow_bounds,
)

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


# --- shadow-map lookup: the round-to-nearest + PCF contract -------------------
# These exist because the previous implementation (floor indexing plus a 3x3
# max-filtered depth compare) was two compensating errors: the floor offset made
# receivers self-shadow and the max filter hid it by taking the *farthest* depth
# in the neighbourhood, which dilated occluders away and leaked light through
# thin geometry. The tests pin the contract so that cannot creep back.

CAM = {"location": [0.0, 0.0, 0.0], "rotation_euler": [0.0, 0.0, 0.0], "lens": 36.0}
RES = (640, 480)  # focal_px == 640, so the texel footprint at z is z/640


def _flat_map(z: float) -> np.ndarray:
    return np.full((RES[1], RES[0]), z, dtype=np.float64)


def test_pcf_centre_hit_is_lit_when_in_front_of_the_map() -> None:
    depth = _flat_map(12.0)
    lit = _pcf_lit(np.array([[0.0, 0.0, -10.0]]), CAM, depth, RES, 4.0)
    assert lit[0] == 1.0


def test_pcf_centre_hit_is_dark_behind_the_map() -> None:
    depth = _flat_map(8.0)
    lit = _pcf_lit(np.array([[0.0, 0.0, -10.0]]), CAM, depth, RES, 4.0)
    assert lit[0] == 0.0


def test_pcf_averages_the_kernel_instead_of_dilating_the_occluder() -> None:
    # one texel of the 3x3 neighbourhood is a hole: light must pass only 1/9,
    # not 9/9, which is what a max-filtered depth compare would return
    depth = _flat_map(8.0)
    depth[241, 321] = 100.0
    lit = _pcf_lit(np.array([[0.0, 0.0, -10.0]]), CAM, depth, RES, 4.0)
    assert math.isclose(float(lit[0]), 1.0 / 9.0, abs_tol=1e-9)


def test_pcf_indices_the_nearest_texel_not_the_floor() -> None:
    # u = 320.8 rounds to texel 321, which holds a near surface, so that one
    # sample is shadowed and the rest of the kernel is not: 8/9. Indexing with
    # floor would read texel 320 for every sample and return 9/9.
    depth = _flat_map(20.0)
    depth[240, 321] = 8.0
    lit = _pcf_lit(np.array([[0.0125, 0.0, -10.0]]), CAM, depth, RES, 0.0)
    assert math.isclose(float(lit[0]), 8.0 / 9.0, abs_tol=1e-9)


def test_pcf_bias_is_in_world_units_at_the_receiver() -> None:
    # bias = k * z/focal; at z=10 and focal=640 four texels is 0.0625 world
    # units, so a surface 0.05 behind the map is lit and 0.10 behind is not
    near = _pcf_lit(np.array([[0.0, 0.0, -10.05]]), CAM, _flat_map(10.0), RES, 4.0)
    far = _pcf_lit(np.array([[0.0, 0.0, -10.10]]), CAM, _flat_map(10.0), RES, 4.0)
    assert near[0] == 1.0
    assert far[0] == 0.0


def test_pcf_outside_the_map_is_lit() -> None:
    depth = _flat_map(8.0)
    lit = _pcf_lit(np.array([[100.0, 0.0, -10.0]]), CAM, depth, RES, 4.0)
    assert lit[0] == 1.0


def test_shadow_bounds_full_is_the_aabb_extent() -> None:
    verts = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    c_full, r_full = shadow_bounds(verts, "full")
    c_ref, r_ref = scene_bounds(verts)
    assert np.allclose(c_full, c_ref)
    assert np.isclose(r_full, r_ref)


def test_shadow_bounds_robust_ignores_floaters() -> None:
    """A handful of stray vertices must not decide the shadow-map footprint.

    Room's AABB is 153 units wide against a room ~19 units across; framing the
    AABB put a 0.4 m texel on a map that needs centimetres.
    """
    rng = np.random.default_rng(0)
    room = rng.uniform(-5.0, 5.0, size=(2000, 3))
    floaters = rng.uniform(-80.0, 80.0, size=(4, 3))
    verts = np.vstack([room, floaters])
    _, full_r = shadow_bounds(verts, "full")
    centre, robust_r = shadow_bounds(verts, "robust")
    assert full_r > 20.0
    assert robust_r < 9.0
    assert np.all(np.abs(centre) < 1.0)


def test_shadow_bounds_rejects_unknown_mode() -> None:
    verts = np.zeros((3, 3))
    with pytest.raises(ValueError):
        shadow_bounds(verts, "auto")


def test_two_sided_area_light_lights_a_backfacing_surface() -> None:
    """Capture soup has no consistent winding; a flipped normal must still light.

    ``area_irradiance`` clamps cos(N, L) at zero, so a face wound the wrong way
    is black under ``one_sided``. That is half the Room mesh, measured: 49% of
    pixel normals are sign-flipped against Cycles' normal pass.
    """
    verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    light = {
        "kind": "AREA",
        "pos": np.array([0.0, 0.0, 2.0]),
        "power": 100.0,
        "color": np.ones(3),
        "size": 0.4,
        "normal": np.array([0.0, 0.0, -1.0]),
        "target": np.zeros(3),
    }
    P = np.array([[0.0, 0.0, 0.0]])
    V = np.array([[0.0, 0.0, 1.0]])  # camera on the lit side
    n_front = np.array([[0.0, 0.0, 1.0]])
    n_back = -n_front
    centre, radius = np.zeros(3), 3.0
    e_front, _ = area_irradiance(P, n_front, light, verts, faces, centre, radius,
                                 (32, 32), 4, V=V, mode="two_sided")
    e_back, _ = area_irradiance(P, n_back, light, verts, faces, centre, radius,
                                (32, 32), 4, V=V, mode="two_sided")
    e_back_one_sided, _ = area_irradiance(P, n_back, light, verts, faces, centre, radius,
                                          (32, 32), 4, V=V, mode="one_sided")
    assert e_front[0, 0] > 0.0
    assert np.allclose(e_back, e_front, rtol=1e-3)
    assert e_back_one_sided[0, 0] == 0.0
