"""Embree primary-ray rasteriser: same contract as ``tsp.raster.rasterize``.

The scanline rasteriser in ``tsp.raster`` is a per-triangle Python loop. It is
exact and dependency-free, and at 5,582 faces it costs 0.24 s per view, which is
fine for the F1 probe. It does not scale to a real capture: the published Room
export is 973,048 faces, where the same loop costs 19.3 s per view and the
shading pass rasterises 16 shadow maps per view on top of that.

This module answers the same question with one ray per pixel against an Embree
BVH: build the accel once per mesh, then each view is a single batched cast. The
returned dict is interchangeable, so a caller can swap backends without touching
the shading code (``TSP_RASTER_BACKEND=embree`` in ``tsp.shade``).

Agreement is asserted in ``tests/test_rayraster.py`` and measured by
``scripts/validate_rayraster.py``: on gt24_flat and gt24 all 24 views match the
scanline pass except for isolated edge pixels (worst 99.999% face-id agreement,
bit-identical depth), and Room drops 19.3 s -> 1.7 s per view.
"""

from __future__ import annotations

import numpy as np

from tsp.raster import NEAR, camera_rays


def primary_rays(cam: dict, res: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """One ray per pixel centre, in world space, (H*W, 3) each."""
    W, H = res
    loc, rot, focal = camera_rays(cam, res)
    xc = (np.arange(W) + 0.5 - W * 0.5) / focal
    yc = -(np.arange(H) + 0.5 - H * 0.5) / focal
    X, Y = np.meshgrid(xc, yc)
    d = X[..., None] * rot[:, 0] + Y[..., None] * rot[:, 1] - rot[:, 2]
    d /= np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-12)
    origins = np.broadcast_to(loc, d.shape)
    return origins.reshape(-1, 3).copy(), d.reshape(-1, 3)


class RayRasteriser:
    """Embree BVH over a triangle soup, reusable across cameras.

    Build cost is paid once (it dominates the first cast for a large mesh), so a
    caller that rasterises many views -- or sixteen shadow maps -- should hold
    one instance rather than call :func:`rasterize` per view.
    """

    def __init__(self, verts: np.ndarray, faces: np.ndarray):
        import trimesh
        from trimesh.ray.ray_pyembree import RayMeshIntersector

        self.verts = np.asarray(verts, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self._mesh = trimesh.Trimesh(
            vertices=self.verts, faces=self.faces, process=False, validate=False
        )
        self._intersector = RayMeshIntersector(self._mesh)

    def rasterize(self, cam: dict, res: tuple[int, int]) -> dict:
        W, H = res
        n_px = W * H
        origins, dirs = primary_rays(cam, res)
        _, rot, _ = camera_rays(cam, res)
        forward = -rot[:, 2]

        face_id = np.full(n_px, -1, dtype=np.int32)
        depth = np.full(n_px, np.inf, dtype=np.float32)
        bary = np.zeros((3, n_px), dtype=np.float32)
        if self.faces.size:
            locs, ray_idx, tri_idx = self._intersector.intersects_location(
                origins, dirs, multiple_hits=False
            )
            if len(ray_idx):
                z = (locs - origins[ray_idx]) @ forward
                keep = z > NEAR
                locs, ray_idx, tri_idx, z = locs[keep], ray_idx[keep], tri_idx[keep], z[keep]
                face_id[ray_idx] = tri_idx.astype(np.int32)
                depth[ray_idx] = z.astype(np.float32)
                bary[:, ray_idx] = self._bary(locs, tri_idx)

        uv = np.stack(
            [
                np.broadcast_to(np.arange(W, dtype=np.float32) + 0.5, (H, W)),
                np.broadcast_to((np.arange(H, dtype=np.float32) + 0.5)[:, None], (H, W)),
            ],
            axis=0,
        )
        return {
            "face_id": face_id.reshape(H, W),
            "bary": bary.reshape(3, H, W),
            "depth": depth.reshape(H, W),
            "uv": uv,
        }

    def _bary(self, locs: np.ndarray, tri_idx: np.ndarray) -> np.ndarray:
        """Barycentrics (w0, w1, w2) of the hit inside the original face.

        Solved in the triangle's own plane, so it carries no dependence on the
        camera or the projection; ``sum(w) == 1`` by construction.
        """
        tri = self.faces[tri_idx]
        p0 = self.verts[tri[:, 0]]
        e1 = self.verts[tri[:, 1]] - p0
        e2 = self.verts[tri[:, 2]] - p0
        rel = locs - p0
        aa = np.einsum("ij,ij->i", e1, e1)
        bb = np.einsum("ij,ij->i", e1, e2)
        cc = np.einsum("ij,ij->i", e2, e2)
        r1 = np.einsum("ij,ij->i", rel, e1)
        r2 = np.einsum("ij,ij->i", rel, e2)
        det = aa * cc - bb * bb
        det = np.where(np.abs(det) < 1e-30, np.nan, det)
        w1 = (cc * r1 - bb * r2) / det
        w2 = (aa * r2 - bb * r1) / det
        w0 = 1.0 - w1 - w2
        w = np.stack([w0, w1, w2], axis=0)
        # a degenerate/zero-area face has no barycentric frame; treat it as w0=1
        w = np.where(np.isfinite(w), w, np.array([[1.0], [0.0], [0.0]]))
        return (w / w.sum(axis=0, keepdims=True)).astype(np.float32)


def rasterize(verts: np.ndarray, faces: np.ndarray, cam: dict, res: tuple[int, int]) -> dict:
    """One-shot convenience wrapper. Prefer :class:`RayRasteriser` for many views."""
    return RayRasteriser(verts, faces).rasterize(cam, res)
