"""Score the two-sided Lambert conventions against isolated per-light renders.

Each file in --calib is a Cycles render of one rig light alone (black world), so
the comparison is not polluted by the other light or by indirect light. For each
image we evaluate the analytic model with one light and each candidate
convention, then report PSNR at unit gain and at the best-fit gain.

Naming: <view>_<rig>_<key|fill>.png or <rig>_<key|fill>.png (view defaults to
the first camera in cameras.json).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import gt_albedo_from_soup, shade_view

MODES = ("abs", "one_sided", "two_sided")
PATTERN = re.compile(r"^(?:(?P<view>v\d{3})_)?(?P<rig>[AB])_(?P<label>key|fill)\.png$")


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24")
    ap.add_argument("--calib", default="out/calib")
    ap.add_argument("--out", default="out/calib_scores.json")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()

    gt = Path(args.gt)
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cameras = {c["view"]: c for c in json.loads((gt / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((gt / "rigs.json").read_text())}
    first_view = next(iter(cameras))

    rows = []
    for path in sorted(Path(args.calib).glob("*.png")):
        m = PATTERN.match(path.name)
        if not m:
            print(f"skip {path.name}", flush=True)
            continue
        view = m["view"] or first_view
        rig_name = m["rig"]
        idx = 0 if m["label"] == "key" else 1
        light = rigs[rig_name]["lights"][idx]
        rig = {"name": rig_name, "lights": [light]}
        cam = cameras[view]
        ref = np.asarray(Image.open(path).convert("RGB")) / 255.0
        res = (ref.shape[1], ref.shape[0])
        ref_lin = srgb_to_linear(ref)

        for mode in MODES:
            out = shade_view(verts, faces, cam, rig, res, albedo, args.samples, mode=mode)
            mask = out["mask"]
            model = np.zeros_like(ref)
            model[mask] = encode_srgb(out["rgb"][mask])
            lin = np.zeros_like(ref)
            lin[mask] = out["rgb"][mask]
            # single scalar gain, least squares in linear space on covered pixels
            denom = float((lin[mask] ** 2).sum())
            gain = float((lin[mask] * ref_lin[mask]).sum() / denom) if denom > 0 else 0.0
            pred_g = np.zeros_like(ref)
            pred_g[mask] = encode_srgb(np.clip(lin[mask] * gain, 0.0, 1.0))
            row = {
                "view": view,
                "rig": rig_name,
                "light": light["type"],
                "label": m["label"],
                "mode": mode,
                "psnr_db": round(psnr(model, ref), 2),
                "psnr_db_gain": round(psnr(pred_g, ref), 2),
                "fit_gain": round(gain, 3),
                "lum_ratio": round(float(model.mean() / max(ref.mean(), 1e-6)), 3),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)

    by_mode: dict[str, list[dict]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    print("--- summary (median psnr_db / psnr_db_gain / |log fit_gain|) ---")
    for mode, sel in by_mode.items():
        p = np.median([r["psnr_db"] for r in sel])
        pg = np.median([r["psnr_db_gain"] for r in sel])
        g = np.median([abs(np.log(max(r["fit_gain"], 1e-6))) for r in sel])
        print(f"{mode:10s} {p:6.2f} {pg:6.2f} {g:5.2f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
