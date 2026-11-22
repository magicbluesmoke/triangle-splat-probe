"""Soft sun visibility by disc sampling (tsp.shade.ray_sun_visibility).

The old path jittered the receiver by a fixed world offset, which silently
assumed a 1 m occluder distance. These tests pin the geometric property that
replaced it: the penumbra width must follow occluder distance, not a constant.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tsp.shade import _sun_cone_dirs, ray_sun_visibility

SUN = {"kind": "SUN", "dir": np.array([0.0, 0.0, -1.0]), "angle_deg": 6.0, "power": 4.0}


def quad(z, half=4.0):
    """A horizontal-ish quad at height z facing the receiver (normal +z)."""
    verts = np.array(
        [[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], float
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    return verts, faces


def receiver(x=0.0, y=0.0, z=0.0):
    return np.array([[x, y, z]], float), np.array([[0.0, 0.0, 1.0]])


def test_cone_samples_lie_inside_the_sun_disc():
    dirs = _sun_cone_dirs(SUN, 32)
    assert dirs.shape == (32, 3)
    np.testing.assert_allclose(np.linalg.norm(dirs, axis=1), 1.0, atol=1e-9)
    ang = np.degrees(np.arccos(np.clip(dirs @ np.array([0.0, 0.0, 1.0]), -1, 1)))
    assert ang.max() <= 0.5 * SUN["angle_deg"] + 1e-6


def test_unoccluded_receiver_is_fully_lit():
    P, N = receiver()
    vis = ray_sun_visibility(np.zeros((3, 3)), np.zeros((0, 3), int), P, N, SUN, 16)
    assert vis[0] == pytest.approx(1.0)


def test_receiver_under_a_wide_blocker_is_fully_shadowed():
    v, f = quad(z=1.0)
    P, N = receiver()
    vis = ray_sun_visibility(v, f, P, N, SUN, 16)
    assert vis[0] == pytest.approx(0.0)


def test_edge_of_blocker_gives_partial_visibility():
    # receiver just inside the blocker's silhouette, so some disc samples see
    # past it: this is the penumbra the shadow map was approximating
    v, f = quad(z=1.0, half=0.02)
    P, N = receiver()
    vis = ray_sun_visibility(v, f, P, N, SUN, 64)
    assert 0.0 < vis[0] < 1.0


def test_penumbra_follows_occluder_distance():
    # same small blocker, same receiver directly under it. Close up the sun's
    # disc is entirely blocked (vis 0); farther away the disc subtends a
    # smaller solid angle at the blocker and the receiver sees part of it. A
    # fixed world-offset jitter cannot reproduce this - it is the bug the ray
    # path replaced.
    v0, f0 = quad(z=0.3, half=0.05)
    v1, f1 = quad(z=3.0, half=0.05)
    P, N = receiver()
    vis_close = ray_sun_visibility(v0, f0, P, N, SUN, 64)[0]
    vis_far = ray_sun_visibility(v1, f1, P, N, SUN, 64)[0]
    assert vis_close == pytest.approx(0.0)
    assert vis_far > 0.5
    assert vis_far > vis_close


def test_empty_mesh_does_not_raise():
    P, N = receiver()
    vis = ray_sun_visibility(np.zeros((0, 3)), np.zeros((0, 3), int), P, N, SUN, 8)
    assert vis[0] == pytest.approx(1.0)
    assert math.isfinite(vis[0])



def test_shade_view_routes_the_sun_through_the_ray_path(monkeypatch):
    # guards the regression that motivated the fix: SUN_VIS_MODE defaults to the
    # geometric path, and shading a sun actually calls it. Asserting on the call
    # rather than on pixels keeps the check independent of camera framing.
    from tsp import shade

    assert shade.SUN_VIS_MODE == "ray"
    calls = []

    def fake(verts, faces, P, N, light, n_samples, eps=1e-3):
        calls.append(n_samples)
        return np.zeros(P.shape[0])

    monkeypatch.setattr(shade, "ray_sun_visibility", fake)

    cam = {
        "view": "t",
        "location": [0.0, 0.0, 6.0],
        "rotation_euler": [0.0, 0.0, 0.0],
        "lens": 28.0,
    }
    verts = np.array(
        [[-2, -2, 0], [2, -2, 0], [2, 2, 0], [-2, 2, 0]], float
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    alb = np.full((2, 3), 0.6)
    rig = {"name": "T", "lights": [{"type": "SUN", "energy": 4.0, "rotation_deg": [0, 0, 0],
                                    "color": [1, 1, 1], "angle_deg": 6.0}]}

    shade.shade_view(verts, faces, cam, rig, (32, 24), alb, 8, mode="one_sided")
    assert calls == [8]

    calls.clear()
    monkeypatch.setattr(shade, "SUN_VIS_MODE", "pcf")
    shade.shade_view(verts, faces, cam, rig, (32, 24), alb, 8, mode="one_sided")
    assert calls == []
