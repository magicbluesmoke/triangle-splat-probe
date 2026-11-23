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
import os

import numpy as np

from tsp import raster as _scanline
from tsp.raster import camera_rays, corner_normals

# Geometry-backend switch: "scanline" (default), "embree", or "auto".
#
# "scanline" is the dependency-free Python rasteriser and stays the default so
# committed evidence is reproducible from a bare checkout. "embree" casts one
# ray per pixel against a cached BVH (tsp.rayraster); it is validated against the
# scanline pass in tests/test_rayraster.py and scripts/validate_rayraster.py.
#
# The crossover is measured, not assumed (out/rayraster_validate.json): at
# 5,582 faces the scanline loop is faster per view (0.21 s vs 0.17 s) and much
# faster per shadow map, because cube maps for a point light rasterise the same
# tiny mesh 96 times and ray cost tracks rays, not triangles. At 973,048 faces
# the loop costs 20.4 s per view against 1.7 s. "auto" therefore takes the ray
# path only above AUTO_MIN_FACES.
RASTER_BACKEND = os.environ.get("TSP_RASTER_BACKEND", "scanline").lower()
AUTO_MIN_FACES = 100_000

_RAY_CACHE: dict = {}


def clear_ray_cache() -> None:
    _RAY_CACHE.clear()


def rasterize(verts: np.ndarray, faces: np.ndarray, cam: dict, res: tuple[int, int]) -> dict:
    """Rasterise one view with the selected backend (same return contract).

    The Embree BVH is built once per mesh and reused, which matters most for the
    shadow maps: a single shaded rig A view rasterises 16 area-light maps plus
    the cube faces, and rebuilding a 973k-triangle accel sixteen times would
    cost more than the shading itself.
    """
    if RASTER_BACKEND == "scanline":
        return _scanline.rasterize(verts, faces, cam, res)
    if RASTER_BACKEND == "auto" and faces.shape[0] < AUTO_MIN_FACES:
        return _scanline.rasterize(verts, faces, cam, res)
    if RASTER_BACKEND not in ("embree", "auto"):
        raise ValueError(
            f"unknown TSP_RASTER_BACKEND {RASTER_BACKEND!r}; use scanline, embree or auto"
        )
    from tsp.rayraster import RayRasteriser

    key = (id(verts), id(faces))
    entry = _RAY_CACHE.get(key)
    if entry is None or entry[0] is not verts or entry[1] is not faces:
        entry = _RAY_CACHE[key] = (verts, faces, RayRasteriser(verts, faces))
    return entry[2].rasterize(cam, res)

# Blender unit calibration, fitted once on view v000 against Cycles direct-only
# renders and then held fixed for every other view (see scripts/shade_validate.py).
# Fitted on the isolated per-light renders at v000 (scripts/score_calib.py),
# one_sided convention. All three are near 1.0, i.e. the Blender light units map
# onto the analytic model directly; the residuals are shadow-edge error.
SUN_GAIN = 1.0
AREA_GAIN = 1.020
POINT_GAIN = 0.984

# Sun penumbra width in units of tan(angle/2), used only by the legacy "pcf"
# sun path where the receiver is jittered by a fixed world offset. SUN_VIS_MODE
# defaults to "ray", which samples the disc direction and needs no such scalar;
# the two constants below exist so the old path can still be compared against.
SUN_PENUMBRA_M = 1.0

# Shadow-map depth bias as a fraction of the scene radius. Too large detaches
# the shadow from the occluder and shifts every edge.
SUN_BIAS_FRAC = 0.005
SUN_SHADOW_MULT = 2
# "pcf" = shadow map with receiver jitter (fast, distance-blind); "ray" = cast
# rays toward samples on the sun disc (correct penumbra at any occluder distance,
# ~n_samples x the receiver count in rays).
SUN_VIS_MODE = "ray"
# Shadow-map bias in texels of the map's own footprint at the receiver. One
# texel is the depth quantisation itself; 2.0 leaves room for the interpolated
# surface differing from the rasterised triangle without punching through.
PCF_BIAS_TEXELS = 4.0
# Half-width of the PCF kernel in texels. 0 is a single texel: tightest
# shadows, no dilation, and the correct rounding makes it viable.
PCF_RADIUS = 1


def scene_bounds(verts: np.ndarray) -> tuple[np.ndarray, float]:
    """Full extent, not percentiles: the floor and walls are single huge planes,
    so a percentile bound leaves most of the set outside the shadow map."""
    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    centre = 0.5 * (lo + hi)
    radius = 1.05 * float(np.linalg.norm(hi - lo) * 0.5)
    return centre, max(radius, 1e-3)


# A shadow-map camera must frame everything that can occlude a receiver, and the
# right extent depends on the scene, not on a heuristic. In the synthetic F1 room
# the walls sit at the AABB edge, so the full extent is required (a percentile
# box cuts them off and shadows fall off the map). A captured soup instead
# carries long-range floaters: Room's AABB is 153 units wide against a room ~19
# units across, and framing it gave a 0.4 m shadow texel where centimetres are
# needed (rig B scored 20.8 dB that way, 36.9 dB framed on the room). So the fit
# is an explicit parameter, defaulting to the full extent that F1's evidence was
# produced with.
SHADOW_FIT_MODES = ("full", "robust")


def shadow_bounds(verts: np.ndarray, mode: str = "full") -> tuple[np.ndarray, float]:
    """Scene centre/radius for shadow-map framing.

    ``full`` keeps the whole AABB (F1 default, and what its committed numbers
    use). ``robust`` frames the 2-98th percentile box, which is the only sane
    choice when floaters inflate the AABB by an order of magnitude.
    """
    if mode == "full":
        return scene_bounds(verts)
    if mode != "robust":
        raise ValueError(f"unknown shadow_fit {mode!r}; use one of {SHADOW_FIT_MODES}")
    lo, hi = np.percentile(verts, [2.0, 98.0], axis=0)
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
            pos = np.asarray(lt["location"], dtype=np.float64)
            target = np.asarray(lt.get("target", [0.0, 0.0, 0.6]), dtype=np.float64)
            normal = target - pos
            normal /= np.linalg.norm(normal)
            out.append({
                "kind": "AREA",
                "pos": pos,
                "power": power,
                "color": color,
                "size": float(lt.get("size", 1.0)),
                "normal": normal,
                "target": target,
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
        # Blender's sun.angle is the angular *diameter*; the penumbra radius at
        # distance d is d * tan(angle/2), not d * tan(angle).
        r = SUN_PENUMBRA_M * math.tan(math.radians(0.5 * light["angle_deg"]))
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
    of a room that surrounds the lamp).

    The faces must be square: a 640x480 face with an 18 mm lens covers 90 deg
    horizontally but only 73.7 deg vertically, so a room that surrounds the lamp
    falls outside the face and reads as shadowed.
    """
    n = max(res)
    cams, depths = [], []
    for ax in CUBE_AXES:
        origin = light["pos"]
        cam = _look_at_cam(origin, origin + np.asarray(ax), 18.0)  # 90 deg FOV
        cams.append(cam)
        depths.append(rasterize(verts, faces, cam, (n, n))["depth"])
    return cams, depths


def cube_lit(P: np.ndarray, light: dict, cams, depths, res, bias: float) -> np.ndarray:
    d = P - light["pos"]
    axis = np.argmax(np.abs(d), axis=1)
    sign = np.take_along_axis(d, axis[:, None], axis=1)[:, 0] > 0
    face = 2 * axis + np.where(sign, 0, 1)
    n = max(res)  # cube maps are square; project in their own pixel space
    lit = np.ones(P.shape[0], dtype=bool)
    finite = np.ones(P.shape[0], dtype=bool)
    for f in range(6):
        sel = face == f
        if not sel.any():
            continue
        u, v, zq = project_points(P[sel], cams[f], (n, n))
        fin = np.isfinite(u) & np.isfinite(v)
        # outside the face frustum is assumed lit: clamping to the border would
        # compare against an unrelated depth and shadow most of the room
        inside = fin & (u >= 0) & (u < n) & (v >= 0) & (v < n)
        uu = np.where(inside, u, -1.0)
        vv = np.where(inside, v, -1.0)
        ui = np.clip(np.floor(uu), 0, n - 1).astype(np.int64)
        vi = np.clip(np.floor(vv), 0, n - 1).astype(np.int64)
        dmap = depths[f][vi, ui]
        sub = (~np.isfinite(dmap)) | (zq <= dmap + bias)
        lit_sub = fin & (~inside | sub)
        lit[np.flatnonzero(sel)] = lit_sub
        finite[np.flatnonzero(sel)] = fin
    return finite & lit


def _pcf_lit(
    P: np.ndarray,
    cam: dict,
    depth: np.ndarray,
    res: tuple[int, int],
    k_bias: float,
) -> np.ndarray:
    """Fraction of a 3x3 texel neighbourhood that sees each point (true PCF).

    Two things matter here and both were wrong before:

    * index the map at the *nearest* texel. ``floor`` lands a receiver a whole
      texel off its own depth, so it self-shadows and needs a crutch.
    * never take the farthest depth in the neighbourhood. ``maximum_filter``
      does exactly that, which dilates the occluder away and leaks light past
      thin geometry (measured: the gold patch received 1.1-2.8x its true
      irradiance, which dragged its fitted albedo 5x low). Averaging nine
      individual depth tests gives a penumbra instead of a hole punch.

    The bias is in world units at the receiver, ``k_bias`` texels of the shadow
    map's own footprint, so it scales with distance instead of being a constant
    guessed per light type.
    """
    u, v, zc = project_points(P, cam, res)
    focal = camera_rays(cam, res)[2]
    footprint = np.where(np.isfinite(zc), zc, 0.0) / max(focal, 1e-9)
    bias = k_bias * footprint
    finite = np.isfinite(u) & np.isfinite(v) & np.isfinite(zc)
    inside = finite & (u >= 0) & (u < res[0]) & (v >= 0) & (v < res[1])
    ui = np.clip(np.floor(np.where(inside, u, 0.0) + 0.5), 0, res[0] - 1).astype(np.int64)
    vi = np.clip(np.floor(np.where(inside, v, 0.0) + 0.5), 0, res[1] - 1).astype(np.int64)
    lit = np.zeros(P.shape[0], dtype=np.float64)
    r = int(PCF_RADIUS)
    n = 0
    for dy in range(-r, r + 1):
        yy = np.clip(vi + dy, 0, res[1] - 1)
        for dx in range(-r, r + 1):
            xx = np.clip(ui + dx, 0, res[0] - 1)
            d = depth[yy, xx]
            lit += ((~np.isfinite(d)) | (zc <= d + bias)).astype(np.float64)
            n += 1
    lit /= float(n)
    # outside the shadow map is assumed lit; otherwise coverage gaps read as
    # shadow, which silently darkens the whole pass
    return np.where(inside, lit, 1.0)


def _sun_cone_dirs(light: dict, n: int) -> np.ndarray:
    """Directions toward the sun disc: a polar cap of angular radius angle/2."""
    d = -np.asarray(light["dir"], dtype=np.float64)
    d = d / np.linalg.norm(d)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(d @ up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    r = math.tan(math.radians(0.5 * float(light["angle_deg"])))
    i = np.arange(n) + 0.5
    rad = r * np.sqrt(i / n)
    th = math.pi * (1.0 + 5.0 ** 0.5) * i
    out = d[None, :] + e1[None, :] * (rad * np.cos(th))[:, None] + e2[None, :] * (
        rad * np.sin(th)
    )[:, None]
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def ray_sun_visibility(
    verts: np.ndarray,
    faces: np.ndarray,
    P: np.ndarray,
    N: np.ndarray,
    light: dict,
    n_samples: int,
    eps: float = 1e-3,
) -> np.ndarray:
    """Soft sun visibility by casting rays toward samples on the sun disc.

    The shadow-map path jitters the *receiver* by a fixed world offset
    (SUN_PENUMBRA_M * tan(angle/2)), which assumes a 1 m occluder distance; the
    penumbra width is then wrong for every other distance and no constant fixes
    both sun-dominated and shadow-heavy views (measured: gain 0.953 -> 0.83
    lifts v018/v020 but costs v006/v011 3-6 dB). Sampling the disc direction
    instead makes the penumbra emerge from the geometry, so occluder distance
    is handled by construction.
    """
    import trimesh

    if faces.size == 0:
        return np.ones(P.shape[0], dtype=np.float64)

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    inter = mesh.ray
    dirs_to_light = _sun_cone_dirs(light, max(int(n_samples), 1))
    lit = np.zeros(P.shape[0], dtype=np.float64)
    for d in dirs_to_light:
        cos = N @ d
        active = cos > 1e-6
        if not active.any():
            continue
        origins = P[active] + N[active] * eps
        rays = np.broadcast_to(d, origins.shape)
        _, idx, _ = inter.intersects_location(origins, rays, multiple_hits=False)
        hit = np.zeros(int(active.sum()), dtype=bool)
        hit[idx] = True
        lit[active] += (~hit)
    return lit / float(len(dirs_to_light))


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
    if light["kind"] == "POINT":
        # Sample the emitter sphere and rebuild the cube map from each sample.
        # Jittering the receiver by the sphere radius punches sample points
        # through surfaces and halves the light (measured 0.5x).
        r = max(float(light.get("radius", 0.0)), 0.02)
        n = max(int(n_samples), 1)
        i = np.arange(n) + 0.5
        phi = np.arccos(1.0 - 2.0 * i / n)
        theta = math.pi * (1.0 + 5.0**0.5) * i
        offs = np.stack(
            [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1
        ) * r
        vis = np.zeros(P.shape[0], dtype=np.float32)
        for off in offs:
            light_s = {**light, "pos": light["pos"] + off}
            cams, depths = cube_shadow_maps(verts, faces, light_s, res)
            b = 0.002 * float(np.linalg.norm(centre - light_s["pos"]))
            vis += cube_lit(P, light_s, cams, depths, res, b).astype(np.float32)
        return vis / float(len(offs))

    # A single sun shadow map covers the whole set; render it at 2x the image
    # resolution so curved-surface shadow edges are not quantised to ~7 mm.
    sres = (SUN_SHADOW_MULT * res[0], SUN_SHADOW_MULT * res[1]) if light["kind"] == "SUN" else res
    cam = light_camera(light, centre, radius, sres)
    depth = rasterize(verts, faces, cam, sres)["depth"]
    vis = np.zeros(P.shape[0], dtype=np.float64)
    # Same texel count on the 2x sun map means a finer world-space bias than the
    # area light gets. That asymmetry is measured, not derived: scaling it up to
    # match the area light's world bias cost 0.8 dB (see the sun sweep in the
    # README), so the tight sun bias stays.
    for off in offsets:
        vis += _pcf_lit(P + off, cam, depth, sres, PCF_BIAS_TEXELS)
    return vis / float(len(offsets))


def lambert_cosine(
    N: np.ndarray, L: np.ndarray, V: np.ndarray, kind: str, mode: str = "abs"
) -> np.ndarray:
    """Cosine term for one light, with the two-sided convention selectable.

    Blender's SUN direction points along light propagation, while POINT/AREA L
    points from the surface toward the light. Normalise to "surface to light"
    first, then:
      abs       |cos|: two-sided but sign-agnostic, so it lights backfaces
      one_sided max(cos, 0) on the geometric normal
      two_sided flip the normal toward the viewer, then max(cos, 0)
    """
    cos = -(N * L).sum(1) if kind == "SUN" else (N * L).sum(1)
    if mode == "abs":
        return np.abs(cos)
    if mode == "one_sided":
        return np.maximum(cos, 0.0)
    if mode == "two_sided":
        s = np.sign((N * V).sum(1))
        s[s == 0.0] = 1.0
        return np.maximum(cos * s, 0.0)
    raise ValueError(f"unknown lambert mode {mode}")


def area_irradiance(
    P: np.ndarray,
    N: np.ndarray,
    light: dict,
    verts: np.ndarray,
    faces: np.ndarray,
    centre: np.ndarray,
    radius: float,
    res: tuple[int, int],
    n_samples: int,
    V: np.ndarray | None = None,
    mode: str = "abs",
) -> np.ndarray:
    """Irradiance from a rectangular area emitter, sampled over its surface.

    A one-sided Lambertian emitter of power P over area A has radiance P/(pi*A);
    the irradiance at a receiver is L_e * A * cos_s * cos_l / d^2, i.e.
    P/pi * cos_s * cos_l / d^2 per sample. Evaluating the center only is wrong
    for a 2 m emitter, which subtends a large solid angle.
    """
    n = light["normal"]
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(n @ up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    k = max(1, math.ceil(math.sqrt(n_samples)))
    step = light["size"] / k
    W = res[0]
    acc = np.zeros((P.shape[0], 3), dtype=np.float64)
    vis_acc = np.zeros(P.shape[0], dtype=np.float64)
    count = 0
    for a in range(k):
        for b in range(k):
            Q = light["pos"] + e1 * ((a + 0.5) * step - 0.5 * light["size"]) + e2 * (
                (b + 0.5) * step - 0.5 * light["size"]
            )
            vec = Q - P
            d2 = np.maximum(np.einsum("ij,ij->i", vec, vec), 1e-6)
            L = vec / np.sqrt(d2)[:, None]
            nrm = N
            if mode == "two_sided" and V is not None:
                # capture soup has no consistent winding: flip the shading
                # normal toward the viewer before the cosine, exactly as the
                # sun/point path does
                sgn = np.sign(np.einsum("ij,ij->i", N, V))
                sgn[sgn == 0.0] = 1.0
                nrm = N * sgn[:, None]
            cos_s = np.maximum(np.einsum("ij,ij->i", nrm, L), 0.0)
            cos_l = np.maximum(-np.einsum("ij,ij->i", L, np.broadcast_to(n, L.shape)), 0.0)

            dist = max(float(np.linalg.norm(centre - Q)), 1e-3)
            focal = 0.62 * W * dist / (2.0 * radius)
            cam = _look_at_cam(Q, centre, focal * 36.0 / W)
            depth = rasterize(verts, faces, cam, res)["depth"]
            vis = _pcf_lit(P, cam, depth, res, PCF_BIAS_TEXELS)
            e = (light["power"] / math.pi) * cos_s * cos_l / d2 * vis
            acc += e[:, None] * light["color"][None, :]
            vis_acc += vis
            count += 1
    # visibility is returned separately so an ambient term can be gated on how
    # much of the emitter each point actually sees
    return acc / count, vis_acc / count


def shade_view(
    verts: np.ndarray,
    faces: np.ndarray,
    cam: dict,
    rig: dict,
    res: tuple[int, int],
    albedo: np.ndarray,
    n_samples: int = 16,
    mode: str = "abs",
    indirect: np.ndarray | None = None,
    shadow_fit: str = "full",
) -> dict:
    """Evaluate one rig through the rasterised G-buffer.

    albedo: (F,3) linear per-face albedo. Returns linear RGB (H,W,3) and the
    per-light irradiance terms used by the albedo solve. `mode` selects the
    two-sided convention (see lambert_cosine). Each term also carries the
    emitter visibility it was scaled by, for ambient-term calibration.

    indirect: optional (F,3) per-face irradiance from tsp.indirect, added to
    every covered pixel of its face as a diffuse bounce.
    """
    rast = rasterize(verts, faces, cam, res)
    fid = rast["face_id"]
    H, W = fid.shape
    mask = fid >= 0
    img = np.zeros((H, W, 3), dtype=np.float32)

    centre, radius = shadow_bounds(verts, shadow_fit)
    tri = verts[faces]
    b = rast["bary"][:, mask].T
    P = np.einsum("mk,mkj->mj", b, tri[fid[mask]])
    cn = corner_normals(verts, faces)
    N = np.einsum("mk,mkj->mj", b, cn[fid[mask]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    V = np.asarray(cam["location"], dtype=np.float64)[None, :] - P
    V /= np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)

    terms = []
    for lt in parse_lights(rig):
        if lt["kind"] == "AREA":
            # proper rectangle sampling: the center-only point approximation is
            # wrong for a 2 m emitter that subtends a large solid angle
            e, v_area = area_irradiance(P, N, lt, verts, faces, centre, radius, res,
                                        n_samples, V=V, mode=mode)
            e = AREA_GAIN * e
            terms.append({"light": "AREA", "E": e, "vis": v_area})
            img[mask] += (albedo[fid[mask]] / math.pi) * e
            continue
        if lt["kind"] == "SUN" and SUN_VIS_MODE == "ray":
            vis = ray_sun_visibility(verts, faces, P, N, lt, n_samples)
        else:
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
        # Open set: walls/floor are single planes. The convention is settled
        # empirically against isolated per-light Cycles renders; see
        # scripts/score_calib.py. Default stays "abs" until the fit says otherwise.
        n_dot_l = lambert_cosine(N, L, V, lt["kind"], mode)
        e = (atten * n_dot_l * vis)[:, None] * lt["color"][None, :]
        terms.append({"light": lt["kind"], "E": e, "vis": vis})
        img[mask] += (albedo[fid[mask]] / math.pi) * e

    if indirect is not None:
        e_ind = indirect[fid[mask]]
        terms.append({"light": "INDIRECT", "E": e_ind})
        img[mask] += (albedo[fid[mask]] / math.pi) * e_ind

    return {"rgb": img, "mask": mask, "face_id": fid, "terms": terms, "depth": rast["depth"]}


def gt_albedo_from_soup(colors_srgb: np.ndarray) -> np.ndarray:
    c = colors_srgb.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
