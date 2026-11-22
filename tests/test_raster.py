"""Geometry-pass tests for the CPU rasteriser.

The regression that matters most: a triangle crossing the near plane used to be
dropped entirely (or produce negative-area barycentrics), which silently deleted
the floor and every wall from the F1 renders.
"""

from __future__ import annotations

import numpy as np

from tsp.raster import _clip_near, camera_coords, face_normals, rasterize

RES = (64, 48)
CAM = {"location": [0.0, 0.0, 0.0], "rotation_euler": [0.0, 0.0, 0.0], "lens": 28.0}


def _triangle(z: float, size: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [[-size, -size, z], [size, -size, z], [0.0, size, z]], dtype=np.float64
    )
    return verts, np.array([[0, 1, 2]], dtype=np.int64)


def test_camera_looks_down_negative_z() -> None:
    verts, _ = _triangle(-2.0)
    cam_pts = camera_coords(verts, CAM, RES)
    assert np.allclose(cam_pts[:, 2], 2.0)


def test_centred_triangle_covers_centre_pixel() -> None:
    verts, faces = _triangle(-2.0)
    rast = rasterize(verts, faces, CAM, RES)
    cy, cx = RES[1] // 2, RES[0] // 2
    assert rast["face_id"][cy, cx] == 0
    assert abs(float(rast["bary"][:, cy, cx].sum()) - 1.0) < 1e-5
    assert abs(float(rast["depth"][cy, cx]) - 2.0) < 1e-5


def test_barycentrics_are_non_negative_inside() -> None:
    verts, faces = _triangle(-3.0)
    rast = rasterize(verts, faces, CAM, RES)
    mask = rast["face_id"] >= 0
    assert mask.any()
    b = rast["bary"][:, mask]
    assert b.min() >= -1e-6
    assert np.allclose(b.sum(axis=0), 1.0, atol=1e-5)


def test_near_plane_clip_keeps_crossing_triangle() -> None:
    # one vertex behind the camera: the old code dropped the whole triangle
    verts = np.array([[-1.0, -1.0, 1.0], [1.0, -1.0, -2.0], [-1.0, 1.0, -2.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    rast = rasterize(verts, faces, CAM, RES)
    assert int((rast["face_id"] == 0).sum()) > 0


def test_clip_returns_front_facing_polygon() -> None:
    tri = np.array([[-1.0, -1.0, -1.0], [1.0, -1.0, 2.0], [-1.0, 1.0, 2.0]])
    pieces = _clip_near(tri, np.eye(3))
    assert pieces
    for pts, bary in pieces:
        assert (pts[:, 2] > 0).all()
        assert np.allclose(bary.sum(axis=1), 1.0)


def test_nearer_triangle_wins_depth_test() -> None:
    near_v, near_f = _triangle(-2.0, size=0.6)
    far_v, far_f = _triangle(-5.0, size=0.6)
    verts = np.vstack([near_v, far_v])
    faces = np.vstack([near_f, far_f + 3])
    rast = rasterize(verts, faces, CAM, RES)
    cy, cx = RES[1] // 2, RES[0] // 2
    assert rast["face_id"][cy, cx] == 0
    assert abs(float(rast["depth"][cy, cx]) - 2.0) < 1e-5


def test_triangle_outside_frustum_writes_nothing() -> None:
    verts = np.array([[9.0, 9.0, -2.0], [9.5, 9.0, -2.0], [9.0, 9.5, -2.0]])
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    rast = rasterize(verts, faces, CAM, RES)
    assert (rast["face_id"] == -1).all()


def test_face_normals_are_unit_length_and_winding_signed() -> None:
    verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    n = face_normals(verts, faces)
    assert np.allclose(np.linalg.norm(n, axis=1), 1.0)
    assert np.allclose(n[0], [0.0, 0.0, 1.0])
