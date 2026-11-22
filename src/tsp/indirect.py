"""Single-bounce indirect light on the face mesh.

The direct pass already knows E_direct at every face. A diffuse surface re-emits
``albedo * E_direct / pi``; every other face receives that radiance scaled by the
pair's form factor, with inter-face occlusion tested by embree. One bounce is the
cheapest geometry-aware indirect term that can still relight with the rig: unlike
a constant ambient it is per-face and view-independent, unlike a no-visibility
gather it does not shine through walls (measured: the naive gather returned
E_ind = 0.75 * E_dir and lost 6-12 dB on every view).
"""

from __future__ import annotations

import numpy as np

from tsp.shade import (
    AREA_GAIN,
    POINT_GAIN,
    SUN_GAIN,
    area_irradiance,
    lambert_cosine,
    parse_lights,
    scene_bounds,
    visibility,
)

RAY_EPS = 1e-4


def face_frame(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Face centroids, unit geometric normals and areas."""
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n = n / np.maximum(2.0 * area[:, None], 1e-12)
    return tri.mean(axis=1), n, area


def face_direct(
    verts: np.ndarray,
    faces: np.ndarray,
    rig: dict,
    res: tuple[int, int] = (640, 480),
    samples: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-face direct irradiance, using the same light model as the shading pass."""
    C, N, _ = face_frame(verts, faces)
    centre, radius = scene_bounds(verts)
    V = np.zeros_like(C)
    E = np.zeros_like(C)
    for lt in parse_lights(rig):
        if lt["kind"] == "AREA":
            e, _ = area_irradiance(C, N, lt, verts, faces, centre, radius, res, samples)
            E += AREA_GAIN * e
            continue
        vis = visibility(verts, faces, C, lt, centre, radius, res, samples)
        if lt["kind"] == "SUN":
            L = np.broadcast_to(lt["dir"], C.shape)
            atten = np.full(C.shape[0], SUN_GAIN * lt["power"])
        else:
            dv = lt["pos"] - C
            d2 = np.maximum(np.einsum("ij,ij->i", dv, dv), 1e-6)
            L = dv / np.sqrt(d2)[:, None]
            atten = POINT_GAIN * lt["power"] / (4.0 * np.pi * d2)
        cos = lambert_cosine(N, L, V, lt["kind"], "one_sided")
        E += (atten * cos * vis)[:, None] * lt["color"][None, :]
    return C, N, E


def _ray_mesh(verts: np.ndarray, faces: np.ndarray):
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - dependency error path
        raise RuntimeError("trimesh+embreex are required for one_bounce()") from exc
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def one_bounce(
    verts: np.ndarray,
    faces: np.ndarray,
    albedo: np.ndarray,
    E_direct: np.ndarray,
    chunk: int = 256,
    mesh=None,
) -> np.ndarray:
    """Per-face irradiance from one diffuse bounce of ``E_direct``.

    Pair visibility is the first triangle hit along the receiver->emitter ray:
    the target itself means clear, anything else means blocked. Rays are cast
    only for pairs whose two cosines are positive, which halves the work.
    """
    C, N, area = face_frame(verts, faces)
    B = albedo * E_direct / np.pi
    mesh = _ray_mesh(verts, faces) if mesh is None else mesh
    n_faces = len(C)
    out = np.zeros_like(C)

    for s in range(0, n_faces, chunk):
        cf = C[s : s + chunk]
        nf = N[s : s + chunk]
        vec = C[None, :, :] - cf[:, None, :]
        d2 = np.maximum(np.einsum("cfk,cfk->cf", vec, vec), 1e-6)
        u = vec / np.sqrt(d2)[..., None]
        cos_f = np.maximum(np.einsum("cfk,ck->cf", u, nf), 0.0)
        cos_g = np.maximum(-np.einsum("cfk,fk->cf", u, N), 0.0)
        valid = (cos_f > 1e-6) & (cos_g > 1e-6)
        # no self-pairs; the diagonal is only in this chunk's columns
        diag = np.arange(len(cf))
        in_chunk = diag < (n_faces - s)
        valid[diag[in_chunk], s + diag[in_chunk]] = False

        fi, gi = np.nonzero(valid)
        if fi.size:
            origins = (cf[fi] + RAY_EPS * nf[fi]).astype(np.float64)
            dirs = u[fi, gi].astype(np.float64)
            hits = mesh.ray.intersects_first(origins, dirs)
            clear = (hits == gi) | (hits < 0)
            w = np.zeros(fi.size, dtype=np.float64)
            w[clear] = area[gi[clear]] * cos_f[fi[clear], gi[clear]] * cos_g[fi[clear], gi[clear]] / d2[
                fi[clear], gi[clear]
            ]
            contrib = np.zeros((len(cf), 3), dtype=np.float64)
            np.add.at(contrib, fi, B[gi] * w[:, None])
            out[s : s + chunk] = contrib
    return out


def rig_indirect(
    verts: np.ndarray,
    faces: np.ndarray,
    albedo: np.ndarray,
    rig: dict,
    res: tuple[int, int] = (640, 480),
    samples: int = 4,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (E_direct, E_indirect) per face for one rig."""
    _, _, E_dir = face_direct(verts, faces, rig, res, samples)
    mesh = _ray_mesh(verts, faces)
    E_ind = one_bounce(verts, faces, albedo, E_dir, chunk=chunk, mesh=mesh)
    return E_dir, E_ind
