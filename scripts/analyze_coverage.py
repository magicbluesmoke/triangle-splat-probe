"""Measure the two F0 failure signatures from renders, not from eyeballing.

Input is a directory written by ``blender/render_soup.py --coverage``:

    <name>_beauty.png   lit render
    <name>_normal.png   world-space normals (RGB)
    <name>_alpha.png    RGBA coverage pass (alpha = geometry)

Per view it reports:

    coverage            fraction of frame with geometry
    silhouette_parts    connected alpha regions with >= 8 px (floating plates)
    part_area_top_frac  area of the largest part / all covered area
    hole_frac           background enclosed by the silhouette / filled silhouette
    normal_median_deg   median angle between neighbouring pixel normals (faceting)
    normal_p95_deg      p95 of the same
    sharp_edge_frac     fraction of covered pixels with >30 deg neighbour jump

``--compare DIR_A DIR_B`` prints the same numbers for both plus beauty PSNR/SSIM, which
is how a pruning change is judged: did the surface get measurably better, or did
nothing change?
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from tsp import metrics


def load_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0


def load_alpha(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGBA").getchannel("A")).astype(np.float32) / 255.0


def neighbour_angles(nrm: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Angles (deg) between each pixel and its right/down neighbour, inside the mask."""
    out = []
    for dy, dx in ((0, 1), (1, 0)):
        a = nrm[: nrm.shape[0] - dy, : nrm.shape[1] - dx]
        b = nrm[dy:, dx:]
        m = mask[: mask.shape[0] - dy, : mask.shape[1] - dx] & mask[dy:, dx:]
        dot = np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)
        out.append(np.degrees(np.arccos(dot))[m])
    return np.concatenate(out) if out else np.zeros(0)


def analyse_view(d: Path, stem: str) -> dict:
    alpha = load_alpha(d / f"{stem}_alpha.png")
    mask = alpha > 0.5
    if mask.sum() < 100:
        return {"view": stem, "error": "fewer than 100 covered pixels"}

    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    lab, n = ndimage.label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    parts = sizes[sizes >= 8]

    nrm = load_rgb(d / f"{stem}_normal.png") * 2.0 - 1.0
    nrm /= np.clip(np.linalg.norm(nrm, axis=-1, keepdims=True), 1e-6, None)
    ang = neighbour_angles(nrm, mask)

    return {
        "view": stem,
        "coverage": round(float(mask.mean()), 4),
        "silhouette_parts": int(len(parts)),
        "part_area_top_frac": round(float(parts.max() / parts.sum()), 4) if len(parts) else 0.0,
        "hole_frac": round(float(holes.sum() / max(filled.sum(), 1)), 5),
        "normal_median_deg": round(float(np.median(ang)), 2) if len(ang) else None,
        "normal_p95_deg": round(float(np.percentile(ang, 95)), 2) if len(ang) else None,
        "sharp_edge_frac": round(float((ang > 30).mean()), 4) if len(ang) else None,
    }


def analyse_dir(d: Path) -> list[dict]:
    rows = []
    for alpha in sorted(d.glob("*_alpha.png")):
        stem = alpha.stem.removesuffix("_alpha")
        rows.append(analyse_view(d, stem))
    return rows


def compare(dir_a: Path, dir_b: Path) -> dict:
    rows = []
    for a_path in sorted(dir_a.glob("*_beauty.png")):
        m = re.search(r"(_v\d+)_beauty\.png$", a_path.name)
        if not m:
            continue
        matches = sorted(dir_b.glob(f"*{m.group(1)}_beauty.png"))
        if not matches:
            continue
        b_path = matches[0]
        a_img = (load_rgb(a_path) * 255).astype(np.uint8)
        b_img = (load_rgb(b_path) * 255).astype(np.uint8)
        rows.append(
            {
                "view": m.group(1),
                "a": a_path.name,
                "b": b_path.name,
                "psnr_db": round(metrics.psnr(a_img, b_img), 3),
                "ssim": round(metrics.ssim(a_img, b_img), 5),
            }
        )
    return {"a": str(dir_a), "b": str(dir_b), "beauty": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), default=None)
    args = ap.parse_args()

    out: dict = {}
    if args.compare:
        a, b = (Path(x) for x in args.compare)
        out["dir_a"] = analyse_dir(a)
        out["dir_b"] = analyse_dir(b)
        out["beauty_delta"] = compare(a, b)
    elif args.dir:
        out["views"] = analyse_dir(Path(args.dir))
    else:
        ap.error("need --dir or --compare")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
