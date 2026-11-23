"""F2 report: does the per-face albedo model survive at capture scale?

Reads the solved albedo (re-solving from the cached pooling pass, which is fast
and keeps this script independent of whatever the sweep wrote), then measures:

* albedo recovery against the capture's own per-face colours,
* held-out relight on a second light rig, raw and with one global gain fitted on
  the *training* rig only,
* the luminance ratio, because PSNR alone hides an exposure error.

The gain exists because the probe's analytic light units were calibrated on the
synthetic room: at capture scale the model runs ~1.4x bright on rig B. Fitting
one scalar on rig A and applying it to the held-out rig is a model parameter, not
a per-view fudge; both numbers are reported so neither is hidden.

Usage:
  python scripts/f2_report.py --dir data/external/room_f2 --out out/f2_room/report.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from tsp import albedo_prior as prior
from tsp.metrics import psnr
from tsp.raster import decode_srgb, encode_srgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tsp.shade as sh

_spec = importlib.util.spec_from_file_location("solve_albedo", ROOT / "scripts/solve_albedo.py")
solve_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solve_mod)

GAIN_VIEWS = 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/external/room_f2")
    ap.add_argument("--rig", default="A")
    ap.add_argument("--relight-rig", default="B")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--mode", default="two_sided")
    ap.add_argument("--shadow-fit", default="robust")
    ap.add_argument("--lam", type=float, default=1000.0)
    ap.add_argument("--relight-views", type=int, default=4)
    ap.add_argument("--cache", default="out/.cache/albedo_pool_f2")
    ap.add_argument("--out", default="out/f2_capture.json")
    args = ap.parse_args()

    root = Path(args.dir)
    views = sorted(c["view"] for c in json.loads((root / "cameras.json").read_text()))
    t0 = time.perf_counter()
    ctx = solve_mod.accumulate(root, args.rig, views, args.samples, args.mode,
                               Path(args.cache), args.shadow_fit)
    t_pool = time.perf_counter() - t0
    faces = ctx["faces"]
    n = faces.shape[0]

    gt_albedo = sh.gt_albedo_from_soup(ctx["soup"].colors[:, :3])
    edges = prior.face_adjacency(faces)
    known = ctx["seen"] > 0
    cap = float(np.median(ctx["ata"][known])) if known.any() else 1.0
    lam = args.lam * cap

    t0 = time.perf_counter()
    albedo, sinfo = solve_mod.solve_prior(ctx["ata"], ctx["atb"], edges, lam, "amg")
    albedo = np.clip(albedo, 0.0, 1.0)
    albedo, fill = prior.fill_unobserved(albedo, ctx["ata"], faces, edges)
    t_solve = time.perf_counter() - t0

    err = solve_mod.face_errors(albedo, gt_albedo, known)
    rmse = float(np.sqrt(np.mean((albedo[known] - gt_albedo[known]) ** 2)))

    # one global gain, fitted on training-rig views only
    g_num = g_den = 0.0
    for v in views[:GAIN_VIEWS]:
        ref = decode_srgb(np.asarray(Image.open(root / "gt" / f"{v}_{args.rig}.png").convert("RGB")))
        out = sh.shade_view(ctx["verts"], faces, ctx["cams"][v], ctx["rigs"][args.rig],
                            ctx["res"], albedo, args.samples, args.mode,
                            shadow_fit=args.shadow_fit)
        m = out["mask"]
        p = out["rgb"][m].reshape(-1, 3)
        r = ref[m].reshape(-1, 3)
        g_num += float((p * r).sum())
        g_den += float((p * p).sum())
    gain = g_num / max(g_den, 1e-12)

    def score(rig: str, n_views: int, g: float, alb: np.ndarray) -> dict:
        rows = []
        for v in views[:n_views]:
            ref = np.asarray(Image.open(root / "gt" / f"{v}_{rig}.png").convert("RGB")) / 255.0
            out = sh.shade_view(ctx["verts"], faces, ctx["cams"][v], ctx["rigs"][rig],
                                ctx["res"], alb, args.samples, args.mode,
                                shadow_fit=args.shadow_fit)
            m = out["mask"]
            pred = np.zeros_like(ref)
            pred[m] = encode_srgb(np.clip(out["rgb"][m] * g, 0.0, 1.0))
            rows.append({"view": v, "psnr_db": round(psnr(pred, ref), 2),
                         "lum_ratio": round(float(pred[m].mean() / max(ref[m].mean(), 1e-9)), 3)})
        return {"per_view": rows,
                "median_db": float(np.median([r["psnr_db"] for r in rows])),
                "min_db": float(np.min([r["psnr_db"] for r in rows])),
                "lum_ratio_median": float(np.median([r["lum_ratio"] for r in rows]))}

    # The capture's own colours are baked radiance, so the solve is only
    # comparable to them up to one scale factor; report the scale-corrected
    # error, which is the number that says whether the *shape* was recovered.
    seen = gt_albedo[known]
    g_a = float((albedo[known] * seen).sum() / max((albedo[known] ** 2).sum(), 1e-12))
    err_scaled = solve_mod.face_errors(albedo * g_a, gt_albedo, known)

    ref_albedo = np.clip(gt_albedo, 0.0, 1.0)

    report = {
        "dir": str(root),
        "faces": int(n),
        "seen_fraction": float(known.mean()),
        "pixels": int(ctx["pixels"]),
        "views_train": len(views),
        "views_holdout": args.relight_views,
        "samples": args.samples,
        "mode": args.mode,
        "shadow_fit": args.shadow_fit,
        "solver": "amg",
        "adjacency": "knn",
        "solver_info": {"levels": sinfo.get("levels"), "code": sinfo.get("code"),
                        "rel_residual_max": max(sinfo.get("rel_residual", [0.0]))},
        "lambda_rel": args.lam,
        "albedo": {"faces_scored": err.get("faces", 0),
                   "median_rel_err": err.get("median_rel_err"),
                   "p90_rel_err": err.get("p90_rel_err"),
                   "rmse_linear": rmse},
        "fill": fill,
        "gain": {"value": gain, "fitted_on": f"{args.rig} x{GAIN_VIEWS} views"},
        "albedo_scale": {"gain_on_seen": g_a,
                         "median_rel_err": err_scaled.get("median_rel_err"),
                         "p90_rel_err": err_scaled.get("p90_rel_err")},
        "train_rig": {"rig": args.rig, "views": GAIN_VIEWS, "gain": 1.0,
                      **score(args.rig, GAIN_VIEWS, 1.0, albedo)},
        "relight_raw": {"rig": args.relight_rig,
                        **score(args.relight_rig, args.relight_views, 1.0, albedo)},
        "relight_gain_matched": {"rig": args.relight_rig,
                                 **score(args.relight_rig, args.relight_views, gain, albedo)},
        "reference_capture_colours": {
            "note": "shading the capture's own per-face colours: the ceiling this "
                    "geometry and these rigs allow, with no fitted albedo",
            "relight_gain_matched": {"rig": args.relight_rig,
                                     **score(args.relight_rig, args.relight_views, gain, ref_albedo)}},
        "seconds": {"pool": round(t_pool, 1), "solve": round(t_solve, 1)},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in
                      ("faces", "seen_fraction", "albedo", "solver_info")}, indent=1))
    print(f"albedo scale {g_a:.3f} -> median rel err "
          f"{report['albedo_scale']['median_rel_err']:.3f} "
          f"(p90 {report['albedo_scale']['p90_rel_err']:.3f})")
    print(f"gain {gain:.3f} | train {report['train_rig']['median_db']} dB "
          f"(lum {report['train_rig']['lum_ratio_median']}) | "
          f"relight raw {report['relight_raw']['median_db']} dB "
          f"(lum {report['relight_raw']['lum_ratio_median']}) | "
          f"gain-matched {report['relight_gain_matched']['median_db']} dB")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
