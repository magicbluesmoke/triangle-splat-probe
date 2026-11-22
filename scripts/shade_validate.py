"""Validate the shading pass: GT albedo in, rig A/B out, compare to Cycles.

If the calibration is wrong this fails loudly at ~10 dB; if calibration is right
the residual is indirect light and penumbra shape, which this direct-only model
cannot reproduce.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import gt_albedo_from_soup, shade_view


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24_flat")
    ap.add_argument("--out", default="out/shade_validate.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--mode", default="one_sided", choices=("abs", "one_sided", "two_sided"))
    args = ap.parse_args()

    gt = Path(args.gt)
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cameras = json.loads((gt / "cameras.json").read_text())
    rigs = {r["name"]: r for r in json.loads((gt / "rigs.json").read_text())}

    rows = []
    for cam in cameras[: args.limit]:
        view = cam["view"]
        for name in ("A", "B"):
            ref = np.asarray(Image.open(gt / "gt" / f"{view}_{name}.png").convert("RGB")) / 255.0
            res = (ref.shape[1], ref.shape[0])
            t0 = time.time()
            out = shade_view(verts, faces, cam, rigs[name], res, albedo, args.samples, mode=args.mode)
            pred = np.zeros_like(ref)
            pred[out["mask"]] = encode_srgb(out["rgb"][out["mask"]])
            dt = time.time() - t0
            row = {
                "view": view,
                "rig": name,
                "psnr_db": round(psnr(pred, ref), 2),
                "lum_ratio": round(float(pred.mean() / max(ref.mean(), 1e-6)), 3),
                "seconds": round(dt, 2),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    for name in ("A", "B"):
        sel = [r for r in rows if r["rig"] == name]
        print(
            f"RIG {name} psnr median {np.median([r['psnr_db'] for r in sel]):.2f} "
            f"min {min(r['psnr_db'] for r in sel):.2f} "
            f"lum_ratio median {np.median([r['lum_ratio'] for r in sel]):.3f}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"views": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
