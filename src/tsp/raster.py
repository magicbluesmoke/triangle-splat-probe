"""CPU triangle rasteriser for the F1 probe.

Fixed-topology, no autograd in the geometric pass: the scene is static, so the
visibility buffers are computed once per view and reused by the fitting loop.

Coordinates follow the Blender camera in cameras.json: -Z forward, +Y up,
lens in mm on a 36 mm sensor (sensor_fit AUTO, landscape).
"""

from __future__ import annotations

import math

import numpy as np

NEAR = 0.05  # clip distance: far enough that projected coords stay well-conditioned
SENSOR_MM = 36.0


def euler_xyz(rot_rad: np.ndarray) -> np.ndarray:
    """Blender's default 'XYZ' euler -> rotation matrix (Rz @ Ry @ Rx)."""
    x, y, z = (float(v) for v in rot_rad)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def camera_rays(cam: dict, res: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (location, rotation, focal_px) for a camera dict."""
    W = res[0]
    rot = euler_xyz(np.asarray(cam["rotation_euler"], dtype=np.float64))
    focal = float(cam.get("lens", 28.0)) / SENSOR_MM * W
    return np.asarray(cam["location"], dtype=np.float64), rot, focal


def project(verts: np.ndarray, cam: dict, res: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World verts -> (u, v, z_cam) pixel coordinates."""
    W, H = res
    loc, rot, focal = camera_rays(cam, res)
    rel = verts - loc
    xc = rel @ rot[:, 0]
    yc = rel @ rot[:, 1]
    zc = rel @ (-rot[:, 2])
    safe = np.where(zc > NEAR, zc, np.nan)
    u = W * 0.5 + focal * xc / safe
    v = H * 0.5 - focal * yc / safe
    return u, v, zc


def camera_coords(verts: np.ndarray, cam: dict, res: tuple[int, int]) -> np.ndarray:
    """World verts -> camera space (x right, y up, z forward)."""
    loc, rot, _ = camera_rays(cam, res)
    rel = verts - loc
    return np.stack([rel @ rot[:, 0], rel @ rot[:, 1], rel @ (-rot[:, 2])], axis=1)


def _clip_near(tri_cam: np.ndarray, tri_bary: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Sutherland-Hodgman against z >= NEAR, then fan-triangulate.

    Returns sub-triangles in camera space together with the original-triangle
    barycentrics of each clipped vertex, so attributes stay correct.
    """
    poly_p: list[np.ndarray] = []
    poly_b: list[np.ndarray] = []
    for i in range(3):
        a, b = tri_cam[i], tri_cam[(i + 1) % 3]
        ba, bb = tri_bary[i], tri_bary[(i + 1) % 3]
        ain, bin_ = a[2] > NEAR, b[2] > NEAR
        if ain:
            poly_p.append(a)
            poly_b.append(ba)
        if ain != bin_:
            t = (NEAR - a[2]) / (b[2] - a[2])
            poly_p.append(a + t * (b - a))
            poly_b.append(ba + t * (bb - ba))
    if len(poly_p) < 3:
        return []
    return [(np.stack([poly_p[0], poly_p[i], poly_p[i + 1]]),
             np.stack([poly_b[0], poly_b[i], poly_b[i + 1]]))
            for i in range(1, len(poly_p) - 1)]


def rasterize(
    verts: np.ndarray,
    faces: np.ndarray,
    cam: dict,
    res: tuple[int, int],
) -> dict:
    """Rasterise an opaque triangle soup.

    Returns face_id (H,W) int32 (-1 = background), bary (3,H,W) float32
    barycentrics of the original face (perspective correct), depth (H,W)
    float32 camera-space z, and uv (2,H,W).
    """
    W, H = res
    cam_pts = camera_coords(verts, cam, res)
    focal = camera_rays(cam, res)[2]

    face_id = np.full((H, W), -1, dtype=np.int32)
    bary = np.zeros((3, H, W), dtype=np.float32)
    depth = np.full((H, W), np.inf, dtype=np.float32)

    xs_all = np.arange(W, dtype=np.float64) + 0.5
    ys_all = np.arange(H, dtype=np.float64) + 0.5
    eye = np.eye(3)

    for f in range(faces.shape[0]):
        idx = faces[f]
        tc = cam_pts[idx]
        if not (tc[:, 2] > NEAR).any():
            continue
        if (tc[:, 2] > NEAR).all():
            pieces = [(tc, eye)]
        else:
            pieces = _clip_near(tc, eye)

        for p3, b3 in pieces:
            z0, z1, z2 = p3[:, 2]
            u0, u1, u2 = W * 0.5 + focal * p3[:, 0] / p3[:, 2]
            v0, v1, v2 = H * 0.5 - focal * p3[:, 1] / p3[:, 2]

            x0 = max(math.floor(min(u0, u1, u2) - 0.5), 0)
            x1 = min(math.ceil(max(u0, u1, u2) + 0.5), W)
            y0 = max(math.floor(min(v0, v1, v2) - 0.5), 0)
            y1 = min(math.ceil(max(v0, v1, v2) + 0.5), H)
            if x0 >= x1 or y0 >= y1:
                continue

            det = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0)
            if abs(det) < 1e-9:
                continue

            xs = xs_all[x0:x1]
            ys = ys_all[y0:y1][:, None]

            w0 = ((u1 - xs) * (v2 - ys) - (u2 - xs) * (v1 - ys)) / det
            w1 = ((u2 - xs) * (v0 - ys) - (u0 - xs) * (v2 - ys)) / det
            w2 = 1.0 - w0 - w1

            inside = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
            if not inside.any():
                continue

            inv = w0 / z0 + w1 / z1 + w2 / z2
            z = 1.0 / inv

            sub = depth[y0:y1, x0:x1]
            take = inside & (z < sub)
            if not take.any():
                continue

            sub[take] = z[take].astype(np.float32)
            face_id[y0:y1, x0:x1][take] = f
            # perspective-correct origin-face barycentrics
            norm = inv[take]
            ob = (
                np.stack([w0[take] / z0, w1[take] / z1, w2[take] / z2], axis=0).T
                @ b3
            ) / norm[:, None]
            bary[:, y0:y1, x0:x1][:, take] = ob.T.astype(np.float32)

    uv = np.stack(
        [np.broadcast_to(xs_all, (H, W)), np.broadcast_to(ys_all[:, None], (H, W))],
        axis=0,
    ).astype(np.float32)
    return {"face_id": face_id, "bary": bary, "depth": depth, "uv": uv}


def surface_points(verts: np.ndarray, faces: np.ndarray, rast: dict) -> np.ndarray:
    """World-space position per pixel, (3,H,W); background = 0."""
    fid = rast["face_id"]
    H, W = fid.shape
    out = np.zeros((3, H, W), dtype=np.float32)
    mask = fid >= 0
    if mask.any():
        tri = verts[faces[fid[mask]]]  # (M,3,3)
        b = rast["bary"][:, mask].T  # (M,3)
        out[:, mask] = np.einsum("mk,mkj->mj", b, tri).T
    return out


def face_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit area-weighted normals from winding, (F,3)."""
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    return (n / np.maximum(norm, 1e-12)).astype(np.float32)


def corner_normals(verts: np.ndarray, faces: np.ndarray, crease_deg: float = 40.0) -> np.ndarray:
    """Per-corner shading normals matching Blender's smooth/flat split.

    The soup writes every face with its own three vertices, so positions are
    welded first; normals are area-weighted and only averaged across a shared
    position when the faces are within `crease_deg` of each other.
    """
    raw = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    unit = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)

    key = np.round(verts, 5)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    acc = np.zeros((inv.max() + 1, 3), dtype=np.float64)
    np.add.at(acc, inv[faces].ravel(), np.repeat(raw, 3, axis=0))
    vn = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)

    corner = vn[inv[faces]]  # (F,3,3)
    cos_t = np.cos(np.radians(crease_deg))
    for i in range(3):
        bad = np.einsum("fj,fj->f", unit, corner[:, i, :]) < cos_t
        corner[bad, i, :] = unit[bad]
    return corner


def normals_at(vert_n: np.ndarray, faces: np.ndarray, rast: dict) -> np.ndarray:
    """Per-pixel interpolated shading normal, flipped toward the camera."""
    fid = rast["face_id"]
    H, W = fid.shape
    out = np.zeros((3, H, W), dtype=np.float32)
    mask = fid >= 0
    if mask.any():
        tri_n = vert_n[faces[fid[mask]]]  # (M,3,3)
        b = rast["bary"][:, mask].T
        out[:, mask] = np.einsum("mk,mkj->mj", b, tri_n).T
    return out


def occluded(
    pts: np.ndarray,
    light_pts: np.ndarray,
    verts: np.ndarray,
    faces: np.ndarray,
    eps: float = 1e-4,
    chunk: int = 2048,
) -> np.ndarray:
    """Binary shadow test: is a triangle between each point and its light sample?"""
    out = np.zeros(pts.shape[0], dtype=np.float32)
    v0 = verts[faces[:, 0]]
    e1 = verts[faces[:, 1]] - v0
    e2 = verts[faces[:, 2]] - v0
    for s in range(0, pts.shape[0], chunk):
        p = pts[s : s + chunk]
        d = light_pts[s : s + chunk] - p
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        dirs = d / np.maximum(dist, 1e-12)
        # Moller-Trumbore against every triangle, chunked over pixels
        pv = np.cross(dirs[:, None, :], e2[None, :, :])
        det = np.einsum("mkj,kj->mk", pv, e1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        tv = p[:, None, :] - v0[None, :, :]
        uu = np.einsum("mkj,mkj->mk", tv, pv) * inv
        qv = np.cross(tv, e1[None, :, :])
        vv = np.einsum("mkj,mkj->mk", dirs[:, None, :], qv) * inv
        tt = np.einsum("mkj,kj->mk", qv, e2) * inv
        hit = ok & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (tt > eps) & (tt < dist - eps)
        out[s : s + chunk] = hit.any(axis=1).astype(np.float32)
    return out


def decode_srgb(rgb: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> linear float."""
    c = rgb.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def encode_srgb(lin: np.ndarray) -> np.ndarray:
    c = np.clip(lin, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
