"""Is the area light's shadow-map visibility the penumbra error?

The model darkens the penumbra by ~0.012 sRGB on v022/v023. Sampling count, PCF
bias, slope bias and shadow-map resolution are all measured and saturated, so the
remaining suspect is the visibility lookup itself (nearest-texel PCF over a coarse
map from a 140-degree camera).

This probe evaluates the *same* emitter samples twice on the same receiver points:

  map  - _pcf_lit on the rasterised shadow map, exactly what shade_view does
  ray  - a brute-force embree ray cast from the receiver to the emitter sample

If ray > map in the penumbra, the lookup is over-occluding. If they agree, the
error is in the emitter geometry or cosine, not the lookup.

Run: .venv/bin/python scripts/area_vis_probe.py --view v022
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb, rasterize
from tsp.shade import (
    AREA_GAIN,
    _look_at_cam,
    _pcf_lit,
    gt_albedo_from_soup,
    parse_lights,
    scene_bounds,
)

GT = Path("data/gt24_flat")
RAY_EPS = 1e-3


def emitter_samples(light: dict, n: int) -> np.ndarray:
    n_vec = light["normal"]
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(n_vec @ up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(n_vec, up)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n_vec, e1)
    k = max(1, math.ceil(math.sqrt(n)))
    step = light["size"] / k
    out = []
    for a in range(k):
        for b in range(k):
            out.append(
                light["pos"]
                + e1 * ((a + 0.5) * step - 0.5 * light["size"])
                + e2 * ((b + 0.5) * step - 0.5 * light["size"])
            )
    return np.array(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", default="v022")
    ap.add_argument("--rig", default="A")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--stride", type=int, default=2, help="pixel stride for the ray probe")
    args = ap.parse_args()

    soup = load_npz(GT / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cams = {c["view"]: c for c in json.loads((GT / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((GT / "rigs.json").read_text())}
    cam = cams[args.view]
    res = (640, 480)

    light = next(lt for lt in parse_lights(rigs[args.rig]) if lt["kind"] == "AREA")
    centre, radius = scene_bounds(verts)
    rast = rasterize(verts, faces, cam, res)
    fid = rast["face_id"]
    H, W = fid.shape
    mask = fid >= 0
    tri = verts[faces]
    b = rast["bary"][:, mask].T
    P = np.einsum("mk,mkj->mj", b, tri[fid[mask]])
    from tsp.shade import corner_normals

    cn = corner_normals(verts, faces)
    N = np.einsum("mk,mkj->mj", b, cn[fid[mask]])
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    # stride the receiver points: 300k receivers x 16 emitters is more rays than
    # the comparison needs, and both sides must see the same points
    flat = np.flatnonzero(mask)
    sub = flat[:: args.stride]
    keep = np.zeros_like(mask)
    keep.ravel()[sub] = True
    yy, xx = np.unravel_index(sub, mask.shape)
    P = P[:: args.stride]
    N = N[:: args.stride]

    # spread emitters and the same per-sample camera the model builds
    Qs = emitter_samples(light, args.samples)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    inter = mesh.ray

    acc_map = np.zeros_like(P)
    acc_ray = np.zeros_like(P)
    vis_map = np.zeros(P.shape[0])
    vis_ray = np.zeros(P.shape[0])
    for Q in Qs:
        dist = float(np.linalg.norm(centre - Q))
        focal = 0.62 * W * dist / (2.0 * radius)
        sh_cam = _look_at_cam(Q, centre, focal * 36.0 / W)
        depth = rasterize(verts, faces, sh_cam, res)["depth"]
        vm = _pcf_lit(P, sh_cam, depth, res, 4.0)

        vec = Q - P
        d = np.linalg.norm(vec, axis=1)
        L = vec / np.maximum(d, 1e-12)[:, None]
        cos_s = np.maximum((N * L).sum(1), 0.0)
        cos_l = np.maximum(-(L @ light["normal"]), 0.0)
        # Offset toward the emitter, so the receiver's own triangle is behind the
        # origin. A normal offset self-hits on inward-wound faces.
        origins = P + L * RAY_EPS
        dirs = Q - origins
        dd = np.linalg.norm(dirs, axis=1)
        dirs = dirs / np.maximum(dd, 1e-12)[:, None]
        locs, idx_ray, _ = inter.intersects_location(origins, dirs, multiple_hits=False)
        hit = np.zeros(P.shape[0], dtype=bool)
        if len(idx_ray):
            t_hit = np.linalg.norm(locs - origins[idx_ray], axis=1)
            real = t_hit < (dd[idx_ray] - RAY_EPS)
            hit[idx_ray[real]] = True
        vr = (~hit).astype(np.float64)

        atten = (light["power"] / math.pi) * cos_s * cos_l / np.maximum(d * d, 1e-6)
        acc_map += (atten * vm)[:, None] * light["color"][None, :]
        acc_ray += (atten * vr)[:, None] * light["color"][None, :]
        vis_map += vm
        vis_ray += vr
    n = len(Qs)
    acc_map, acc_ray = acc_map / n, acc_ray / n
    vis_map, vis_ray = vis_map / n, vis_ray / n

    ref = np.asarray(Image.open(GT / "gt" / f"{args.view}_{args.rig}.png").convert("RGB")).astype(np.float64) / 255
    img_map = np.zeros((H, W, 3))
    img_ray = np.zeros((H, W, 3))
    alb_px = albedo[fid.ravel()[sub]]
    img_map[yy, xx] = encode_srgb((alb_px / math.pi) * AREA_GAIN * acc_map)
    img_ray[yy, xx] = encode_srgb((alb_px / math.pi) * AREA_GAIN * acc_ray)

    pen = (vis_map > 0.02) & (vis_map <= 0.98)
    print(f"view {args.view} rig {args.rig} sampled px {P.shape[0]} penumbra px {int(pen.sum())}")
    print(f"vis mean map {vis_map.mean():.4f} ray {vis_ray.mean():.4f}")
    print(f"penumbra vis map {vis_map[pen].mean():.4f} ray {vis_ray[pen].mean():.4f}")
    print(f"penumbra E map {acc_map[pen].mean():.4f} ray {acc_ray[pen].mean():.4f}")
    print(f"area-only PSNR vs GT: map {psnr(img_map, ref, keep):.2f} ray {psnr(img_ray, ref, keep):.2f}")
    print(f"ray - map vis mean in penumbra {(vis_ray[pen] - vis_map[pen]).mean():+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
