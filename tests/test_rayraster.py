"""Equivalence and plumbing tests for the Embree ray backend.

The backend is only useful if it is a drop-in replacement: the shading pass and
the albedo solve both consume ``face_id``, ``depth`` and ``bary`` and nothing
else. These tests pin that contract against the scanline rasteriser on small
scenes where the two can be compared exactly, and pin the mesh-cache behaviour
that keeps 16 shadow maps per view from rebuilding a BVH sixteen times.
"""

from __future__ import annotations

import numpy as np
import pytest

import tsp.rayraster as rr
from tsp import shade
from tsp.raster import rasterize as scanline
from tsp.raster import surface_points

RES = (64, 48)
CAM = {"location": [0.0, 0.0, 0.0], "rotation_euler": [0.0, 0.0, 0.0], "lens": 28.0}


def _two_planes() -> tuple[np.ndarray, np.ndarray]:
    """A near triangle in front of a large far one; both face the camera."""
    verts = np.array(
        [
            [-0.4, -0.4, -1.5], [0.4, -0.4, -1.5], [0.0, 0.5, -1.5],  # near
            [-3.0, -3.0, -4.0], [3.0, -3.0, -4.0], [0.0, 3.0, -4.0],  # far
        ],
        dtype=np.float64,
    )
    faces = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    return verts, faces


def test_ray_backend_matches_scanline_face_depth_bary() -> None:
    verts, faces = _two_planes()
    a = scanline(verts, faces, CAM, RES)
    b = rr.rasterize(verts, faces, CAM, RES)

    both = (a["face_id"] >= 0) & (b["face_id"] >= 0)
    assert both.any()
    agree = (a["face_id"] == b["face_id"]) & both
    assert agree.sum() / both.sum() > 0.999
    # coverage must not drift: a pixel one pass covers and the other misses is a
    # real geometry bug, not an edge tie
    assert np.abs((a["face_id"] >= 0).astype(int) - (b["face_id"] >= 0).astype(int)).sum() <= 2
    assert np.allclose(a["depth"][both], b["depth"][both], atol=1e-4)
    assert np.allclose(a["bary"][:, both], b["bary"][:, both], atol=1e-5)


def test_ray_backend_puts_the_near_plane_in_front() -> None:
    verts, faces = _two_planes()
    rast = rr.rasterize(verts, faces, CAM, RES)
    cy, cx = RES[1] // 2, RES[0] // 2
    assert rast["face_id"][cy, cx] == 0
    assert abs(float(rast["depth"][cy, cx]) - 1.5) < 1e-5


def test_ray_barycentrics_reconstruct_the_surface() -> None:
    verts, faces = _two_planes()
    rast = rr.rasterize(verts, faces, CAM, RES)
    pts = surface_points(verts, faces, rast)
    ref = surface_points(verts, faces, scanline(verts, faces, CAM, RES))
    mask = rast["face_id"] >= 0
    assert np.allclose(pts[:, mask], ref[:, mask], atol=1e-4)


def test_background_rays_hit_nothing() -> None:
    verts, faces = _two_planes()
    cam = {"location": [0.0, 0.0, 0.0], "rotation_euler": [0.0, 0.0, 2.0], "lens": 28.0}
    rast = rr.rasterize(verts, faces, cam, RES)
    assert (rast["face_id"] == -1).any()
    assert np.all(np.isinf(rast["depth"][rast["face_id"] == -1]))
    assert np.allclose(rast["bary"][:, rast["face_id"] == -1], 0.0)


def test_empty_soup_is_all_background() -> None:
    verts = np.zeros((0, 3))
    faces = np.zeros((0, 3), dtype=np.int64)
    rast = rr.rasterize(verts, faces, CAM, RES)
    assert (rast["face_id"] == -1).all()
    assert np.isinf(rast["depth"]).all()


def test_backend_switch_builds_one_bvh_per_mesh(monkeypatch) -> None:
    verts, faces = _two_planes()
    monkeypatch.setattr(shade, "RASTER_BACKEND", "embree")
    shade.clear_ray_cache()
    first = shade.rasterize(verts, faces, CAM, RES)
    assert len(shade._RAY_CACHE) == 1
    entry = next(iter(shade._RAY_CACHE.values()))
    shade.rasterize(verts, faces, CAM, RES)
    # same arrays -> same cached accel, no second build
    assert next(iter(shade._RAY_CACHE.values())) is entry
    assert np.array_equal(first["face_id"], shade.rasterize(verts, faces, CAM, RES)["face_id"])


def test_backend_switch_default_is_the_scanline_pass(monkeypatch) -> None:
    verts, faces = _two_planes()
    monkeypatch.setattr(shade, "RASTER_BACKEND", "scanline")
    shade.clear_ray_cache()
    a = shade.rasterize(verts, faces, CAM, RES)
    b = scanline(verts, faces, CAM, RES)
    assert np.array_equal(a["face_id"], b["face_id"])
    assert shade._RAY_CACHE == {}


def test_auto_stays_scanline_below_the_crossover(monkeypatch) -> None:
    verts, faces = _two_planes()
    monkeypatch.setattr(shade, "RASTER_BACKEND", "auto")
    shade.clear_ray_cache()
    shade.rasterize(verts, faces, CAM, RES)
    assert shade._RAY_CACHE == {}


def test_auto_takes_the_ray_path_above_the_crossover(monkeypatch) -> None:
    verts, faces = _two_planes()
    monkeypatch.setattr(shade, "RASTER_BACKEND", "auto")
    monkeypatch.setattr(shade, "AUTO_MIN_FACES", 1)
    shade.clear_ray_cache()
    shade.rasterize(verts, faces, CAM, RES)
    assert len(shade._RAY_CACHE) == 1


def test_unknown_backend_raises(monkeypatch) -> None:
    verts, faces = _two_planes()
    monkeypatch.setattr(shade, "RASTER_BACKEND", "cuda")
    with pytest.raises(ValueError):
        shade.rasterize(verts, faces, CAM, RES)


def test_backend_switch_matches_scanline_on_a_split_camera() -> None:
    verts, faces = _two_planes()
    cam = {"location": [0.5, -0.2, 0.4], "rotation_euler": [0.2, 0.1, 0.3], "lens": 35.0}
    a = scanline(verts, faces, cam, RES)
    b = rr.RayRasteriser(verts, faces).rasterize(cam, RES)
    both = (a["face_id"] >= 0) & (b["face_id"] >= 0)
    if both.any():
        agree = (a["face_id"] == b["face_id"]) & both
        assert agree.sum() / both.sum() > 0.995


@pytest.mark.parametrize("z", [-1.5, -4.0])
def test_depth_matches_camera_space_z(z: float) -> None:
    verts, faces = _two_planes()
    rast = rr.rasterize(verts, faces, CAM, RES)
    d = rast["depth"][rast["depth"] < np.inf]
    assert np.any(np.isclose(d, abs(z), atol=1e-4))
