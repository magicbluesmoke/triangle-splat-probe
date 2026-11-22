"""F1 — linear per-face albedo solve.

The shading model is linear in albedo:

    I_p = (a_f / pi) * S_p,      S_p = sum_l E_l,p

where E_l,p is the analytic irradiance of light l at pixel p (attenuation,
Lambert cosine, visibility, light colour), independent of the albedo. Pooling
every pixel of every face over the training views gives, per face and channel,
an independent scalar least squares:

    a_f,c = pi * sum_p I_p,c S_p,c / sum_p S_p,c^2

Faces with no evidence fall back to the mean solved albedo. Albedo is solved
from rig A only; rig B beauty renders are the held-out relight check.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

import tsp.shade as sh
from tsp.off_io import load_npz
from tsp.raster import encode_srgb

RIDGE = 1e-6


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    c = img.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def solve(gt: Path, rig: str, views: list[str], samples: int, mode: str):
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    n_faces = faces.shape[0]
    cams = {c["view"]: c for c in json.loads((gt / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((gt / "rigs.json").read_text())}
    res = (640, 480)

    ata = np.zeros((n_faces, 3))
    atb = np.zeros((n_faces, 3))
    seen = np.zeros(n_faces, dtype=np.int64)
    pixels = 0

    for view in views:
        img = srgb_to_linear(np.asarray(Image.open(gt / "gt" / f"{view}_{rig}.png").convert("RGB")))
        out = sh.shade_view(verts, faces, cams[view], rigs[rig], res, np.zeros((n_faces, 3)), samples, mode)
        mask = out["mask"]
        fid = out["face_id"][mask]
        s = np.zeros((int(mask.sum()), 3))
        for term in out["terms"]:
            s += term["E"]
        target = img[mask]
        np.add.at(ata, fid, s * s)
        np.add.at(atb, fid, s * target)
        np.add.at(seen, fid, 1)
        pixels += int(mask.sum())

    ridge = RIDGE * float(np.median(ata[seen > 0])) if (seen > 0).any() else RIDGE
    albedo = np.pi * atb / (ata + ridge)
    albedo = np.clip(albedo, 0.0, 1.0)
    known = seen > 0
    if known.any():
        albedo[~known] = np.median(albedo[known], axis=0)
    else:
        albedo[:] = 0.5
    return albedo, {"faces": int(n_faces), "seen_faces": int(known.sum()), "pixels": pixels, "ridge": ridge}, known


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24")
    ap.add_argument("--rig", default="A")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--mode", default="one_sided")
    ap.add_argument("--relight-rig", default="B")
    ap.add_argument("--relight-views", type=int, default=6)
    ap.add_argument("--out", default="out/albedo_solve.json")
    args = ap.parse_args()

    gt = Path(args.gt)
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    cams = {c["view"]: c for c in json.loads((gt / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((gt / "rigs.json").read_text())}
    gt_albedo = sh.gt_albedo_from_soup(soup.colors[:, :3])

    train_views = sorted(cams)
    albedo, stats, known = solve(gt, args.rig, train_views, args.samples, args.mode)

    # albedo accuracy against the GT albedo the renderer used, over faces the
    # cameras actually saw (hidden interior faces carry no evidence)
    err = np.abs(albedo - gt_albedo)
    per_face = np.linalg.norm(err, axis=1) / np.maximum(np.linalg.norm(gt_albedo, axis=1), 1e-6)
    report = {
        "stats": stats,
        "albedo_psnr_db": psnr(albedo[known], gt_albedo[known]) if known.any() else None,
        "albedo_median_rel_err": float(np.median(per_face[known])) if known.any() else None,
        "albedo_p90_rel_err": float(np.percentile(per_face[known], 90)) if known.any() else None,
    }

    # per-material breakdown (faces are grouped by their exact GT albedo)
    _, mat_ids = np.unique(np.round(gt_albedo, 6), axis=0, return_inverse=True)
    mats = []
    for m in range(int(mat_ids.max()) + 1):
        sel = (mat_ids == m) & known
        if not sel.any():
            continue
        mats.append(
            {
                "gt": np.round(gt_albedo[sel][0], 3).tolist(),
                "solved": np.round(np.median(albedo[sel], axis=0), 3).tolist(),
                "median_rel_err": float(np.median(per_face[sel])),
                "faces": int(sel.sum()),
            }
        )
    report["materials"] = mats

    # held-out relight: render the other rig with the solved albedo and compare
    relight = []
    for view in sorted(cams)[: args.relight_views]:
        ref = np.asarray(Image.open(gt / "gt" / f"{view}_{args.relight_rig}.png").convert("RGB")) / 255.0
        out = sh.shade_view(verts, faces, cams[view], rigs[args.relight_rig], (640, 480), albedo, args.samples, args.mode)
        pred = np.zeros_like(ref)
        pred[out["mask"]] = encode_srgb(out["rgb"][out["mask"]])
        relight.append({"view": view, "psnr_db": round(psnr(pred, ref), 2)})
    report["relight"] = relight
    report["relight_median_db"] = float(np.median([r["psnr_db"] for r in relight])) if relight else None

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("stats", "albedo_psnr_db", "albedo_median_rel_err", "relight_median_db")}, indent=2))
    print("materials:", json.dumps(mats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())