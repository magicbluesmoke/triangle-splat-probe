"""Where does the direct model disagree with a matched direct-only render?

Compares three images per view: the analytic model, the canonical GT, and a fresh
``max_bounces=0`` Cycles render (out/b0_check). The b0 render is the reference the
model should match; the GT differs from it only by sampling and denoise. Residuals
are split by visibility class (fully lit / penumbra / shadow) and by distance to
the shadow boundary, because those separate the candidate causes: PCF bias and sun
sampling live at the boundary, albedo or light gain errors live in the interior,
and denoise noise is high-frequency everywhere.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import gt_albedo_from_soup, shade_view

GT = Path("data/gt24_lambert")
B0 = Path("out/b0_check")


def load_srgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64) / 255.0


def classes(vis: np.ndarray) -> dict[str, np.ndarray]:
    """Split by emitter visibility: 1 = lit, 0 = shadow."""
    return {
        "lit": vis > 0.98,
        "penumbra": (vis > 0.02) & (vis <= 0.98),
        "shadow": vis <= 0.02,
    }


def boundary_band(mask: np.ndarray, width: int = 3) -> np.ndarray:
    """Pixels within `width` of a class boundary (either side)."""
    grown = ndimage.binary_dilation(mask, iterations=width)
    shrunk = ndimage.binary_erosion(mask, iterations=width)
    return grown ^ shrunk


def highpass_std(img: np.ndarray, mask: np.ndarray) -> float:
    lum = img.mean(axis=2)
    hp = lum - ndimage.uniform_filter(lum, size=3)
    return float(hp[mask].std())


def analyse(view: str, rig: str, verts, faces, albedo, cams, rigs, samples) -> dict:
    cam = cams[view]
    gt = load_srgb(GT / "gt" / f"{view}_{rig}.png")
    b0 = load_srgb(B0 / f"{view}_{rig}_b0.png")
    o = shade_view(verts, faces, cam, rigs[rig], (640, 480), albedo, samples, mode="one_sided")
    m = o["mask"]
    pred = np.zeros_like(gt)
    pred[m] = encode_srgb(o["rgb"][m])
    vis = np.mean([t["vis"] for t in o["terms"]], axis=0)
    fid = o["face_id"][m]
    vis_full = np.ones(o["face_id"].shape)
    vis_full[m] = vis
    cls_full = classes(vis_full)
    cls = {k: v[m] for k, v in cls_full.items()}
    alb = albedo[fid].mean(axis=1)

    r_mg = (pred - gt)[m]
    r_mb = (pred - b0)[m]
    r_bg = (b0 - gt)[m]

    rows = {}
    for name, mask in cls.items():
        if mask.sum() < 200:
            rows[name] = None
            continue
        rows[name] = {
            "n": int(mask.sum()),
            "model-gt": round(float(r_mg[mask].mean()), 4),
            "model-b0": round(float(r_mb[mask].mean()), 4),
            "b0-gt": round(float(r_bg[mask].mean()), 4),
            "model-b0_abs": round(float(np.abs(r_mb[mask]).mean()), 4),
        }

    # penumbra split by how deep the edge is: within 3 px of a class boundary vs interior
    shadow_like = cls_full["shadow"] | cls_full["penumbra"]
    edge = boundary_band(shadow_like)[m]
    interior = ~edge
    edge_rows = {}
    for name, mask in (("edge", edge), ("interior", interior)):
        if mask.sum() < 200:
            continue
        edge_rows[name] = {
            "n": int(mask.sum()),
            "model-b0": round(float(r_mb[mask].mean()), 4),
            "model-b0_abs": round(float(np.abs(r_mb[mask]).mean()), 4),
        }

    # material clusters: residual vs mean albedo (albedo error would correlate)
    q = np.round(alb, 3)
    mat_rows = []
    for value in np.unique(q):
        sel = q == value
        if sel.sum() < 100:
            continue
        mat_rows.append({
            "albedo": float(value),
            "n": int(sel.sum()),
            "model-b0": round(float(r_mb[sel].mean()), 4),
            "model-gt": round(float(r_mg[sel].mean()), 4),
        })

    return {
        "view": view,
        "rig": rig,
        "psnr": {"model-gt": round(psnr(pred, gt), 2), "model-b0": round(psnr(pred, b0), 2),
                 "b0-gt": round(psnr(b0, gt), 2)},
        "bands": rows,
        "edges": edge_rows,
        "materials": mat_rows,
        "hp_std": {"model-gt": round(highpass_std(pred - gt, m), 4),
                   "model-b0": round(highpass_std(pred - b0, m), 4),
                   "b0-gt": round(highpass_std(b0 - gt, m), 4)},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="v006,v011,v014,v015,v020,v022")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--out", default="out/shadow_diagnose.json")
    args = ap.parse_args()
    views = [v.strip() for v in args.views.split(",") if v.strip()]

    soup = load_npz(GT / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cams = {c["view"]: c for c in json.loads((GT / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((GT / "rigs.json").read_text())}

    rows = []
    for view in views:
        for rig in ("A",):
            if not (B0 / f"{view}_{rig}_b0.png").exists():
                print(f"missing {B0 / f'{view}_{rig}_b0.png'}", flush=True)
                continue
            row = analyse(view, rig, verts, faces, albedo, cams, rigs, args.samples)
            rows.append(row)
            print(json.dumps({"view": view, "psnr": row["psnr"], "bands": row["bands"],
                              "edges": row["edges"], "hp": row["hp_std"]}), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
