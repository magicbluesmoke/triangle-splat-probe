"""F8 — can lambda be chosen without albedo ground truth?

The F7 close-out found the shipped rule (held-out albedo p90 on deliberately
zeroed faces) does not transfer: three classes gave three argmins (room 1e3,
hall 1e4, gallery 1e3) and the hall's own albedo p90 minimum is at 1e3, so the
held-out sample is not just a weak proxy, it is a wrong one. It is also
unusable on a real capture, where no albedo GT exists at all.

This script tests the replacement: choose lambda by the per-face residual on
HELD-OUT VIEWS, a statistic that needs only captured images.

    train = even-indexed views of rig A   -> pooled normal equations
    test  = odd-indexed views of rig A    -> per-face relative radiance residual

Both statistics are computed from the same solve, so the comparison is fair:
  * oracle  = p90 per-face albedo error against GT (synthetic only)
  * cv_view = p90 per-face relative residual on the held-out views

The rule is accepted if its argmin matches or nearly matches the oracle's on
every class and the albedo cost of the mismatch is small, and — the real test —
if it does so on a class that was not used to diagnose the problem.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import solve_albedo as sa  # noqa: E402
import tsp.shade as sh  # noqa: E402
from tsp.raster import encode_srgb  # noqa: E402

REL_FLOOR = 0.05  # a face that is nearly black cannot report a relative error


def per_face_view_residual(ctx: dict, albedo: np.ndarray, gt: Path, rig: str,
                           views: list[str], samples: int, mode: str,
                           shadow_fit: str) -> dict:
    """Pool |pred - ref| / ref per face over the held-out views.

    The ratio is taken after pooling, not per pixel: a per-pixel ratio blows up
    on near-black pixels and would measure the denominator, not the model.
    """
    n = ctx["faces"].shape[0]
    num = np.zeros(n)
    den = np.zeros(n)
    for view in views:
        ref = np.asarray(Image.open(gt / "gt" / f"{view}_{rig}.png").convert("RGB")) / 255.0
        out = sh.shade_view(ctx["verts"], ctx["faces"], ctx["cams"][view],
                            ctx["rigs"][rig], ctx["res"], albedo, samples, mode,
                            shadow_fit=shadow_fit)
        mask = out["mask"]
        pred = np.zeros_like(ref)
        pred[mask] = encode_srgb(out["rgb"][mask])
        fid = out["face_id"][mask]
        err = np.abs(pred[mask] - ref[mask]).mean(axis=1)
        lit = ref[mask].mean(axis=1)
        num += np.bincount(fid, weights=err, minlength=n)
        den += np.bincount(fid, weights=lit, minlength=n)
    seen = den > 0
    rel = num[seen] / np.maximum(den[seen], REL_FLOOR * seen.sum() / max(seen.sum(), 1))
    return {
        "faces": int(seen.sum()),
        "median_rel_err": float(np.median(rel)),
        "p90_rel_err": float(np.percentile(rel, 90)),
    }


def run_class(gt: Path, rig: str, test_rig: str, samples: int, mode: str,
              shadow_fit: str, cache: Path, relight_views: int) -> dict:
    views = sorted(c["view"] for c in json.loads((gt / "cameras.json").read_text()))
    train = views[0::2]
    test = views[1::2][:relight_views]
    ctx = sa.accumulate(gt, rig, train, samples, mode, cache, shadow_fit)
    faces = ctx["faces"]
    gt_albedo = sh.gt_albedo_from_soup(ctx["soup"].colors[:, :3])
    edges = sa.build_edges(ctx["verts"], faces, "welded")
    known = ctx["seen"] > 0
    cap = float(np.median(ctx["ata"][known])) if known.any() else 1.0

    rows = []
    for lam_rel in sa.SWEEP:
        lam = lam_rel * cap
        if lam == 0.0:
            albedo = sa._plain(ctx["ata"], ctx["atb"])
        else:
            albedo = np.clip(sa.solve_prior(ctx["ata"], ctx["atb"], edges, lam)[0], 0.0, 1.0)
        albedo, _ = (albedo, None) if lam == 0.0 else sa.prior.fill_unobserved(
            albedo, ctx["ata"], faces, edges)
        rows.append({
            "lambda_rel": lam_rel,
            "albedo": sa.face_errors(albedo, gt_albedo, known),
            "cv_view": per_face_view_residual(ctx, albedo, gt, test_rig, test,
                                              samples, mode, shadow_fit),
        })
        print(f"  lam={lam_rel:<8.4g} albedo_p90={rows[-1]['albedo']['p90_rel_err']:.4f} "
              f"cv_p90={rows[-1]['cv_view']['p90_rel_err']:.4f}", flush=True)

    oracle = min(rows, key=lambda r: (r["albedo"]["p90_rel_err"], r["lambda_rel"]))
    cv = min(rows, key=lambda r: (r["cv_view"]["p90_rel_err"], r["lambda_rel"]))
    return {
        "gt": str(gt), "class": gt.name, "train_views": len(train),
        "test_views": test, "coverage": float(known.mean()),
        "oracle_lambda_rel": oracle["lambda_rel"],
        "oracle_albedo_p90": oracle["albedo"]["p90_rel_err"],
        "cv_lambda_rel": cv["lambda_rel"],
        "cv_albedo_p90": cv["albedo"]["p90_rel_err"],
        "regret_p90": cv["albedo"]["p90_rel_err"] - oracle["albedo"]["p90_rel_err"],
        "rows": rows,
    }


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean()
    rb -= rb.mean()
    den = float(np.sqrt((ra ** 2).sum() * (rb ** 2).sum()))
    return float((ra * rb).sum() / den) if den else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", nargs="+",
                    default=["data/gt24_flat", "data/f7_hall", "data/f7_gallery"])
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--mode", default="one_sided")
    ap.add_argument("--shadow-fit", default="full")
    ap.add_argument("--relight-views", type=int, default=6)
    ap.add_argument("--cache", default="out/.cache/albedo_pool")
    ap.add_argument("--out", default="out/f8_lambda_rule.json")
    args = ap.parse_args()

    reports = []
    for gt in args.gt:
        print(f"\n== {gt}", flush=True)
        r = run_class(Path(gt), "A", "A", args.samples, args.mode, args.shadow_fit,
                      Path(args.cache), args.relight_views)
        r["rank_corr_p90"] = spearman([x["albedo"]["p90_rel_err"] for x in r["rows"]],
                                      [x["cv_view"]["p90_rel_err"] for x in r["rows"]])
        reports.append(r)
        print(f"  -> oracle {r['oracle_lambda_rel']:.4g} ({r['oracle_albedo_p90']:.4f})  "
              f"cv {r['cv_lambda_rel']:.4g} ({r['cv_albedo_p90']:.4f})  "
              f"regret {r['regret_p90']:+.4f}  rho {r['rank_corr_p90']:.2f}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(reports, indent=2))
    hit = sum(r["oracle_lambda_rel"] == r["cv_lambda_rel"] for r in reports)
    near = sum(r["regret_p90"] <= 0.01 for r in reports)
    print(json.dumps({"classes": len(reports), "exact_argmin_match": hit,
                      "within_0.01_p90": near,
                      "mean_rank_corr": round(float(np.mean([r["rank_corr_p90"] for r in reports])), 3)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
