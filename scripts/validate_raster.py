"""Validate the CPU rasteriser against Blender's ground-truth passes.

Checks, for every camera in a GT set:
  - albedo PSNR (rasterised GT face colours vs gt/<view>_albedo.png)
  - face-normal angular error vs gt/<view>_normal.png
  - coverage fraction (pixels owned by a triangle)
  - rasterise seconds

This is the instrument gate: the fitting loop is only meaningful if the
geometry pass reproduces the renderer.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.off_io import load_npz
from tsp.raster import decode_srgb, face_normals, rasterize, surface_points


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return float(10.0 * np.log10(1.0 / max(mse, 1e-12)))


def angular_error_deg(n_pred: np.ndarray, n_gt: np.ndarray, mask: np.ndarray) -> dict:
    p = n_pred[:, mask].T
    g = n_gt[:, mask].T
    p /= np.maximum(np.linalg.norm(p, axis=1, keepdims=True), 1e-12)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    cos = np.clip(np.sum(p * g, axis=1), -1.0, 1.0)
    deg = np.degrees(np.arccos(cos))
    return {
        "median_deg": float(np.median(deg)),
        "p95_deg": float(np.percentile(deg, 95)),
        "mean_deg": float(np.mean(deg)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24")
    ap.add_argument("--out", default="out/raster_validate.json")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    gt = Path(args.gt)
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    colors = soup.colors[:, :3].astype(np.float64) / 255.0
    cameras = json.loads((gt / "cameras.json").read_text())
    fn = face_normals(verts, faces)

    rows = []
    for cam in cameras[: args.limit]:
        view = cam["view"]
        alb = np.asarray(Image.open(gt / "gt" / f"{view}_albedo.png").convert("RGB")) / 255.0
        nrm_png = np.asarray(Image.open(gt / "gt" / f"{view}_normal.png").convert("RGB")) / 255.0
        n_gt = (decode_srgb(nrm_png * 255.0) * 2.0 - 1.0)  # (H,W,3)
        res = (alb.shape[1], alb.shape[0])

        t0 = time.time()
        rast = rasterize(verts, faces, cam, res)
        dt = time.time() - t0

        fid = rast["face_id"]
        mask = fid >= 0
        pred = np.zeros_like(alb)
        pred[mask] = colors[fid[mask]]

        # per-pixel face normal, flipped toward the camera (two-sided surfaces)
        loc = np.asarray(cam["location"], dtype=np.float64)
        p = surface_points(verts, faces, rast)
        n_pix = np.zeros((3, res[1], res[0]), dtype=np.float64)
        n_pix[:, mask] = fn[fid[mask]].T
        view_dir = loc[:, None, None] - p
        flip = np.sum(n_pix * view_dir, axis=0) < 0
        n_pix[:, flip] *= -1.0

        err = angular_error_deg(n_pix, n_gt.transpose(2, 0, 1), mask)
        row = {
            "view": view,
            "albedo_psnr_db": round(psnr(pred, alb), 2),
            "coverage": round(float(mask.mean()), 4),
            "raster_seconds": round(dt, 3),
            **{k: round(v, 2) for k, v in err.items()},
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = {
        "views": len(rows),
        "albedo_psnr_db_min": min(r["albedo_psnr_db"] for r in rows),
        "albedo_psnr_db_median": float(np.median([r["albedo_psnr_db"] for r in rows])),
        "normal_median_deg_worst": max(r["median_deg"] for r in rows),
        "coverage_min": min(r["coverage"] for r in rows),
        "raster_seconds_median": float(np.median([r["raster_seconds"] for r in rows])),
        "pass": all(r["albedo_psnr_db"] > 30.0 and r["median_deg"] < 3.0 for r in rows),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"summary": summary, "views": rows}, indent=2))
    print("SUMMARY " + json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
