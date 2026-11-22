"""F0 report: quantify whether a lit soup render actually shows directional shading.

Reads the three passes written by blender/render_soup.py and reports, per view:

  coverage        fraction of pixels covered by the soup (low coverage = the view is useless)
  clip_frac       fraction of object pixels at or above 254 (overexposure hides shading)
  shade_gain      in-mask luminance std / mean  (0 = flat, unlit-looking)
  n_dot_l_corr    correlation between the fitted shading direction and luminance
  fitted_dir      best-fit light direction recovered from the render
  dir_error_deg   angle between fitted and reported key-light direction

The fitted direction is the diagnostic that matters: if shading is real, the render's own
normals predict its luminance, and the recovered direction lands near the key light.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

LUM = (0.2126, 0.7152, 0.0722)


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255.0


def luminance(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * LUM[0] + img[..., 1] * LUM[1] + img[..., 2] * LUM[2]


def analyse_view(beauty_p: Path, albedo_p: Path, normal_p: Path, key_dir=None) -> dict:
    b, a, n = load(beauty_p), load(albedo_p), load(normal_p)
    # object mask from the albedo pass: anything that differs from the flat background
    bg = a[0, 0]
    mask = np.abs(a - bg).max(axis=-1) > 0.01
    if mask.sum() < 100:
        return {"view": beauty_p.stem, "error": "object covers fewer than 100 pixels"}

    nrm = n[mask] * 2.0 - 1.0
    nrm /= np.clip(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6, None)
    lum_b = luminance(b)[mask]

    # least squares: luminance ~ w . N  -> w points along the shading direction
    A = np.hstack([nrm, np.ones((len(nrm), 1))])
    coef, *_ = np.linalg.lstsq(A, lum_b, rcond=None)
    w = coef[:3]
    wn = float(np.linalg.norm(w))
    fitted = (w / wn).tolist() if wn > 1e-6 else [0, 0, 0]
    pred = nrm @ (w / wn) if wn > 1e-6 else np.zeros(len(nrm))
    corr = float(np.corrcoef(pred, lum_b)[0, 1]) if pred.std() > 1e-9 else 0.0

    out = {
        "view": beauty_p.stem,
        "coverage": round(float(mask.mean()), 4),
        "clip_frac": round(float((b.max(axis=-1)[mask] >= 254 / 255).mean()), 4),
        "lum_mean": round(float(lum_b.mean()), 3),
        "lum_std": round(float(lum_b.std()), 3),
        "shade_gain": round(float(lum_b.std() / max(lum_b.mean(), 1e-6)), 3),
        "n_dot_l_corr": round(corr, 3),
        "fitted_dir": [round(x, 3) for x in fitted],
        "verdict": "shaded" if corr > 0.4 and wn > 1e-3 else "flat/unlit-looking",
    }
    if key_dir:
        k = np.asarray(key_dir, dtype=np.float64)
        k /= np.linalg.norm(k)
        f = np.asarray(fitted, dtype=np.float64)
        dot = float(np.clip(np.dot(k, f), -1.0, 1.0))
        out["key_dir"] = [round(x, 3) for x in k.tolist()]
        out["dir_error_deg"] = round(math.degrees(math.acos(dot)), 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="out/f0")
    ap.add_argument("--key", default=None, help="key light position; omit if unknown (real captures)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    d = Path(args.dir)
    key = [float(x) for x in args.key.split(",")] if args.key else None
    views = []
    for beauty in sorted(d.glob("*_beauty.png")):
        stem = beauty.stem.removesuffix("_beauty")
        albedo = d / f"{stem}_albedo.png"
        normal = d / f"{stem}_normal.png"
        if not (albedo.exists() and normal.exists()):
            continue
        views.append(analyse_view(beauty, albedo, normal, key))

    report = {"dir": str(d), "views": views}
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
