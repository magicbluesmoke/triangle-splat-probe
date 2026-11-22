"""Experiment: one-bounce irradiance cache at face level, no inter-face visibility.

Purpose is a cheap, geometry-aware indirect term. The gather uses the face's own
Lambertian radiance (albedo * direct/pi) as the emitter, so it is view-independent
and relights with the rig. Inter-face occlusion is not tested in this version; the
question is whether the term is in the right shape before paying for a BVH.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import (
    AREA_GAIN,
    POINT_GAIN,
    SUN_GAIN,
    area_irradiance,
    gt_albedo_from_soup,
    lambert_cosine,
    parse_lights,
    scene_bounds,
    shade_view,
    visibility,
)

GT = Path("data/gt24_lambert")


def face_frame(verts, faces):
    tri = verts[faces]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n, axis=1)
    n /= np.maximum(2.0 * area[:, None], 1e-12)
    return tri.mean(axis=1), n, area


def face_direct(verts, faces, rig, res=(640, 480), samples=4):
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


def one_bounce(C, N, area, albedo, E_dir, chunk=256):
    B = albedo * E_dir / np.pi
    out = np.zeros_like(C)
    for s in range(0, len(C), chunk):
        cf = C[s : s + chunk]
        nf = N[s : s + chunk]
        vec = C[None, :, :] - cf[:, None, :]          # (c,F,3) f -> g
        d2 = np.maximum(np.einsum("cfk,cfk->cf", vec, vec), 1e-6)
        inv = 1.0 / np.sqrt(d2)
        u = vec * inv[..., None]
        cos_f = np.maximum(np.einsum("cfk,ck->cf", u, nf), 0.0)
        cos_g = np.maximum(-np.einsum("cfk,fk->cf", u, N), 0.0)
        contrib = B[None, :, :] * (area[None, :, None] * cos_f[..., None] * cos_g[..., None] / d2[..., None])
        out[s : s + chunk] = contrib.sum(axis=1)
    return out


def main() -> int:
    soup = load_npz(GT / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cams = {c["view"]: c for c in json.loads((GT / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((GT / "rigs.json").read_text())}
    C, N, area = face_frame(verts, faces)
    E_dirs = {}
    cache = {}
    for rig in ("A", "B"):
        _, _, E_dirs[rig] = face_direct(verts, faces, rigs[rig])
        cache[rig] = one_bounce(C, N, area, albedo, E_dirs[rig])
        print("rig", rig, "E_dir mean", E_dirs[rig].mean(0).round(3), "E_ind mean", cache[rig].mean(0).round(3),
              "p99", np.percentile(cache[rig], 99, axis=0).round(3), flush=True)
    np.savez("out/indirect_cache_novis.npz", A=cache["A"], B=cache["B"], E_dir_A=E_dirs["A"], E_dir_B=E_dirs["B"])

    for rig in ("A", "B"):
        rows = []
        for view in sorted(cams):
            ref_srgb = np.asarray(Image.open(GT / "gt" / f"{view}_{rig}.png").convert("RGB")).astype(np.float64) / 255.0
            o = shade_view(verts, faces, cams[view], rigs[rig], (640, 480), albedo, 4, mode="one_sided")
            m = o["mask"]
            base = np.zeros_like(ref_srgb)
            base[m] = encode_srgb(o["rgb"][m])
            di = cache[rig][o["face_id"][m]]
            pred = np.zeros_like(ref_srgb)
            pred[m] = encode_srgb(o["rgb"][m] + (albedo[o["face_id"][m]] / np.pi) * di)
            rows.append({"view": view, "base": round(psnr(base, ref_srgb), 2),
                         "ind": round(psnr(pred, ref_srgb), 2)})
        print("RIG", rig, "median", round(float(np.median([r["base"] for r in rows])), 2),
              "->", round(float(np.median([r["ind"] for r in rows])), 2))
        for r in rows:
            print(f"  {r['view']} {r['base']:5.2f} -> {r['ind']:5.2f} d={r['ind']-r['base']:+.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
