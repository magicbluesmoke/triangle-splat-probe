"""Shading pass for the F1 probe.

Takes the rasteriser's G-buffer (position, face normal, visibility) and evaluates
rig A or rig B with soft shadow maps. Geometry and lights are static, so every
buffer here is computed once per (view, rig) and reused by the albedo solve.

Blender light units:
  SUN   energy is irradiance in W/m^2 at the surface
  POINT energy is radiant power in W; irradiance falls as P / (4*pi*d^2)
  AREA  energy is radiant power in W; approximated as a one-sided emitter with
        intensity P / pi, so irradiance ~ P / (pi*d^2)
Lambert outgoing radiance is albedo/pi * E * cos(surface, light).
"""

from __future__ import annotations

import math

import numpy as np

from tsp.raster import camera_rays, corner_normals, rasterize

# Blender unit calibration, fitted once on view v000 against Cycles direct-only
# renders and then held fixed for every other view (see scripts/shade_validate.py).
SUN_GAIN = 1.0
AREA_GAIN = 1.0
POINT_GAIN = 1.0

# Representative occluder-to-receiver distance for the sun's angular radius.
SUN_PENUMBRA_M = 0.5


def scene_bounds(verts: np.ndarray) -> tuple[np.ndarray, float]:
    """Full extent, not percentiles: the floor and walls are single huge planes,
    so a percentile bound leaves most of the set outside the shadow map."""
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    centre = 0.5 * (lo + hi)
    radius = 1.05 * float(np.linalg.norm(hi - lo) * 0.5)
    return centre, max(radius, 1e-3)


def _euler(rot: np.ndarray) -> np.ndarray:
    x, y, z = (float(v) for v in rot)
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def parse_lights(rig: dict) -> list[dict]:
    out = []
    for lt in rig["lights"]:
        kind = lt["type"].upper()
        color = np.asarray(lt.get("color", [1, 1, 1]), dtype=np.float64)
        power = float(lt["energy"])
        if kind == "SUN":
            rot = _euler(np.radians(lt["rotation_deg"]))
            direction = -rot[:, 2]
            out.append({
                "kind": "SUN",
                "dir": direction / np.linalg.norm(direction),
                "power": power,
                "color": color,
                "angle_deg": float(lt.get("angle_deg", 6.0)),
            })
        elif kind == "POINT":
            out.append({
                "kind": "POINT",
                "pos": np.asarray(lt["location"], dtype=np.float64),
                "power": power,
                "color": color,
                "radius": float(lt.get("radius", 0.0)),
            })
        elif kind == "AREA":
            out.append({
                "kind": "AREA",
                "pos": np.asarray(lt["location"], dtype=np.float64),
                "power": power,
                "color": color,
                "size": float(lt.get("size", 1.0)),
            })
        else:
            raise ValueError(f"unsupported light type {kind}")
    return out


def _rot_to_euler(R: np.ndarray) -> list[float]:
    """R = Rz @ Ry @ Rx -> (x, y, z) radians."""
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    y = math.asin(sy)
    if abs(sy) < 0.999999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        z = 0.0
    return [x, y, z]


def _look_at_cam(origin: np.ndarray, target: np.ndarray, lens_mm: float) -> dict:
    fwd = target - origin
    fwd = fwd / np.linalg.norm(fwd)
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ up_hint)) > 0.95:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rot = np.stack([right, up, -fwd], axis=1)
    return {"location": origin.tolist(), "rotation_euler": _rot_to_euler(rot), "lens": lens_mm}


def light_camera(light: dict, centre: np.ndarray, radius: float, res: tuple[int, int]) -> dict:
    W = res[0]
    if light["kind"] == "SUN":
        dist = 40.0 * radius
        origin = centre - light["dir"] * dist
    else:
        origin = light["pos"]
        dist = max(float(np.linalg.norm(centre - origin)), 1e-3)
    focal = 0.62 * W * dist / (2.0 * radius)
    return _look_at_cam(origin, centre, focal * 36.0 / W)


def project_points(P: np.ndarray, cam: dict, res: tuple[int, int]):
    loc, rot, focal = camera_rays(cam, res)
    rel = P - loc
    xc = rel @ rot[:, 0]
    yc = rel @ rot[:, 1]
    zc = rel @ (-rot[:, 2])
    safe = np.where(zc > 1e-6, zc, np.nan)
    u = res[0] * 0.5 + focal * xc / safe
    v = res[1] * 0.5 - focal * yc / safe
    return u, v, zc


def _jitter(light: dict, centre: np.ndarray, radius: float, n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros((1, 3))
    if light["kind"] == "SUN":
        d = light["dir"]
        r = SUN_PENUMBRA_M * math.tan(math.radians(light["angle_deg"]))
    elif light["kind"] == "AREA":
        d = centre - light["pos"]
        d = d / np.linalg.norm(d)
        r = 0.5 * light["size"]
    else:
        d = centre - light["pos"]
        d = d / np.linalg.norm(d)
        r = max(light["radius"], 0.02)
    e1 = np.cross(d, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.cross(d, [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([e1 * math.cos(a) * r + e2 * math.sin(a) * r for a in ang])


CUBE_AXES = [
    (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0), (0.0, -1.0, 0.0),
    (0.0, 0.0, 1.0), (0.0, 0.0, -1.0),
]


def cube_shadow_maps(verts, faces, light, res):
    """Six 90-degree depth maps for a point light (a single frustum misses most
    of a room that surrounds the lamp)."""
    cams, depths = [], []
    for ax in CUBE_AXES:
        origin = light["pos"]
        cam = _look_at_cam(origin, origin + np.asarray(ax), 18.0)  # 90 deg FOV
        cams.append(cam)
        depths.append(rasterize(verts, faces, cam, res)["depth"])
    return cams, depths


def cube_lit(P: np.ndarray, light: dict, cams, depths, res, bias: float) -> np.ndarray:
    d = P - light["pos"]
    axis = np.argmax(np.abs(d), axis=1)
    sign = np.take_along_axis(d, axis[:, None], axis=1)[:, 0] > 0
    face = 2 * axis + np.where(sign, 0, 1)
    lit = np.ones(P.shape[0], dtype=bool)
    finite = np.ones(P.shape[0], dtype=bool)
    for f in range(6):
        sel = face == f
        if not sel.any():
            continue
        u, v, zq = project_points(P[sel], cams[f], res)
        fin = np.isfinite(u) & np.isfinite(v)
        uu = np.where(fin, u, -1.0)
        vv = np.where(fin, v, -1.0)
        ui = np.clip(np.round(uu), 0, res[0] - 1).astype(np.int64)
        vi = np.clip(np.round(vv), 0, res[1] - 1).astype(np.int64)
        dmap = depths[f][vi, ui]
        sub = (~np.isfinite(dmap)) | (zq <= dmap + bias)
        lit_sub = fin & sub
        lit[np.flatnonzero(sel)] = lit_sub
        fin_sub = fin
        finite[np.flatnonzero(sel)] = fin_sub
    return finite & lit


def visibility(
    verts: np.ndarray,
    faces: np.ndarray,
    P: np.ndarray,
    light: dict,
    centre: np.ndarray,
    radius: float,
    res: tuple[int, int],
    n_samples: int = 4,
) -> np.ndarray:
    """Fraction of light samples that see each point (soft shadow term)."""
    offsets = _jitter(light, centre, radius, n_samples)
    bias = 0.01 * radius if light["kind"] == "SUN" else 0.002 * float(
        np.linalg.norm(centre - light["pos"])
    )
    if light["kind"] == "POINT":
        cams, depths = cube_shadow_maps(verts, faces, light, res)
        vis = np.zeros(P.shape[0], dtype=np.float32)
        for off in offsets:
            vis += cube_lit(P + off, light, cams, depths, res, bias).astype(np.float32)
        return vis / float(len(offsets))

    cam = light_camera(light, centre, radius, res)
    depth = rasterize(verts, faces, cam, res)["depth"]
    vis = np.zeros(P.shape[0], dtype=np.float32)
    for off in offsets:
        u, v, zq = project_points(P + off, cam, res)
        finite = np.isfinite(u) & np.isfinite(v)
        u = np.where(finite, u, -1.0)
        v = np.where(finite, v, -1.0)
        ui = np.clip(np.round(u), 0, res[0] - 1)
        vi = np.clip(np.round(v), 0, res[1] - 1)
        dmap = depth[vi.astype(np.int64), ui.astype(np.int64)]
        inside = finite & (u >= 0) & (u < res[0]) & (v >= 0) & (v < res[1])
        lit = (~np.isfinite(dmap)) | (zq <= dmap + bias)
        # outside the shadow map is assumed lit; otherwise coverage gaps read as
        # shadow, which silently darkens the whole pass
        vis += (finite & (~inside | lit)).astype(np.float32)
    return vis / float(len(offsets))


def shade_view(
    verts: np.ndarray,
    faces: np.ndarray,
    cam: dict,
    rig: dict,
    res: tuple[int, int],
    albedo: np.ndarray,
    n_samples: int = 16,
) -> dict:
    """Evaluate one rig through the rasterised G-buffer.

    albedo: (F,3) linear per-face albedo. Returns linear RGB (H,W,3) and the
    per-light irradiance terms used by the albedo solve.
    """
    rast = rasterize(verts, faces, cam, res)
    fid = rast["face_id"]
    H, W = fid.shape
    mask = fid >= 0
    img = np.zeros((H, W, 3), dtype=np.float32)

    centre, radius = scene_bounds(verts)
    tri = verts[faces]
    b = rast["bary"][:, mask].T
    P = np.einsum("mk,mkj->mj", b, tri[fid[mask]])
    cn = corner_normals(verts, faces)
    N = np.einsum("mk,mkj->mj", b, cn[fid[mask]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

    terms = []
    for lt in parse_lights(rig):
        vis = visibility(verts, faces, P, lt, centre, radius, res, n_samples)
        if lt["kind"] == "SUN":
            L = np.broadcast_to(lt["dir"], P.shape)
            atten = np.full(P.shape[0], SUN_GAIN * lt["power"])
        else:
            dv = lt["pos"] - P
            d2 = np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-6)
            L = dv / np.sqrt(d2)[:, None]
            if lt["kind"] == "POINT":
                atten = POINT_GAIN * lt["power"] / (4.0 * math.pi * d2)
            else:
                atten = AREA_GAIN * lt["power"] / (math.pi * d2)
        # Open set: walls/floor are single planes. |N.L| matches Cycles on the
        # closed-box views and over-lights the outside-facing views 12-19 by up
        # to 1.8x; the exact two-sided convention is still unresolved.
        n_dot_l = np.abs(np.einsum("ij,ij->i", N, L))
        e = (atten * n_dot_l * vis)[:, None] * lt["color"][None, :]
        terms.append({"light": lt["kind"], "E": e})
        img[mask] += (albedo[fid[mask]] / math.pi) * e

    return {"rgb": img, "mask": mask, "face_id": fid, "terms": terms, "depth": rast["depth"]}


def gt_albedo_from_soup(colors_srgb: np.ndarray) -> np.ndarray:
    c = colors_srgb.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
