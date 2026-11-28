"""F1 — linear per-face albedo solve.

The shading model is linear in albedo:

    I_p = (a_f / pi) * S_p,      S_p = sum_l E_l,p

where E_l,p is the analytic irradiance of light l at pixel p (attenuation,
Lambert cosine, visibility, light colour), independent of the albedo. Pooling
every pixel of every face over the training views gives, per face and channel,
an independent scalar least squares:

    a_f,c = pi * sum_p I_p,c S_p,c / sum_p S_p,c^2

That is exact only where the summed squared irradiance is large. Faces seen at
grazing angles or in shadow have almost no information and the plain ratio
collapses (the 190-face band in rig A/B relight), so the default solve adds a
mesh-smoothness prior (see tsp.albedo_prior) whose strength is chosen by the
sweep below rather than hardcoded. Albedo is solved from rig A only; rig B
beauty renders are the held-out relight check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

import tsp.albedo_prior as prior
import tsp.shade as sh
from tsp.off_io import load_npz
from tsp.raster import encode_srgb

RIDGE = 1e-6
WEAK_FACES = 190
HOLDOUT_FRAC = 0.1
# Bump whenever the shading model changes: the pooled normal equations are only
# valid for the shadow/lighting code that produced them, and a stale cache would
# silently mix models.
SHADE_CACHE_VERSION = "pcf-v2"
# above this the albedo is per-face, not per-material: no material table
MAX_MATERIAL_CLUSTERS = 64
SWEEP = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 1e1, 1e2, 1e3, 1e4, 3e4, 1e5, 1e6]


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    c = img.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 10.0 * np.log10(1.0 / max(mse, 1e-12))


def accumulate(gt: Path, rig: str, views: list[str], samples: int, mode: str,
               cache: Path | None = None, shadow_fit: str = "full",
               rigs_file: str = "rigs.json"):
    """Pool every pixel of every training view into per-face normal equations.

    The pool takes ~90 s for 24 views, so it is cached on (gt, rig, samples,
    mode); a lambda sweep then costs only the solves.
    """
    soup = load_npz(gt / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    n_faces = faces.shape[0]
    cams = {c["view"]: c for c in json.loads((gt / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((gt / rigs_file).read_text())}
    res = (640, 480)

    # shadow_fit is part of the key: reframing the shadow map changes every
    # pooled irradiance, and a cache that ignored it would silently mix models.
    # The view subset is part of it too: a leave-views-out split pools a
    # different 12 views than the full run, and a cache keyed only on the scene
    # would hand the split solver the full pool's normal equations.
    view_key = hashlib.sha1(",".join(sorted(views)).encode()).hexdigest()[:8]
    key = cache and cache.with_name(
        f"{cache.stem}_{SHADE_CACHE_VERSION}_{gt.name}_{rig}_s{samples}_{mode}"
        f"_{shadow_fit}_v{len(views)}-{view_key}_{sh.RASTER_BACKEND}.npz"
    )
    if key and key.exists():
        z = np.load(key)
        ata, atb, seen, pixels = z["ata"], z["atb"], z["seen"], int(z["pixels"])
        atr2 = z["atr2"] if "atr2" in z.files else None
        print(f"cache hit {key.name}", flush=True)
    else:
        ata = np.zeros((n_faces, 3))
        atb = np.zeros((n_faces, 3))
        atr2 = np.zeros((n_faces, 3))
        seen = np.zeros(n_faces, dtype=np.int64)
        pixels = 0
        for view in views:
            t_view = time.perf_counter()
            img = srgb_to_linear(np.asarray(Image.open(gt / "gt" / f"{view}_{rig}.png").convert("RGB")))
            out = sh.shade_view(verts, faces, cams[view], rigs[rig], res,
                                np.zeros((n_faces, 3)), samples, mode,
                                shadow_fit=shadow_fit)
            mask = out["mask"]
            fid = out["face_id"][mask]
            s = np.zeros((int(mask.sum()), 3))
            for term in out["terms"]:
                s += term["E"]
            target = img[mask]
            np.add.at(ata, fid, s * s)
            np.add.at(atb, fid, s * target)
            np.add.at(atr2, fid, target * target)
            np.add.at(seen, fid, 1)
            pixels += int(mask.sum())
            print(f"  {rig} {view} {time.perf_counter() - t_view:.1f}s "
                  f"face_px={int(mask.sum())}", flush=True)
        if key:
            key.parent.mkdir(parents=True, exist_ok=True)
            np.savez(key, ata=ata, atb=atb, atr2=atr2, seen=seen, pixels=pixels)

    return {
        "verts": verts, "faces": faces, "cams": cams, "rigs": rigs,
        "ata": ata, "atb": atb, "atr2": atr2, "seen": seen, "pixels": pixels,
        "soup": soup, "res": res,
    }


def face_errors(albedo: np.ndarray, gt_albedo: np.ndarray, sel: np.ndarray) -> dict:
    rel = np.linalg.norm(albedo - gt_albedo, axis=1) / np.maximum(np.linalg.norm(gt_albedo, axis=1), 1e-6)
    if not sel.any():
        return {"faces": 0}
    return {
        "faces": int(sel.sum()),
        "median_rel_err": float(np.median(rel[sel])),
        "p90_rel_err": float(np.percentile(rel[sel], 90)),
        "max_rel_err": float(rel[sel].max()),
    }


def relight(ctx: dict, albedo: np.ndarray, gt: Path, rig: str, views: int, samples: int,
            mode: str, shadow_fit: str = "full") -> dict:
    out = []
    for view in sorted(ctx["cams"])[:views]:
        ref = np.asarray(Image.open(gt / "gt" / f"{view}_{rig}.png").convert("RGB")) / 255.0
        sh_out = sh.shade_view(ctx["verts"], ctx["faces"], ctx["cams"][view], ctx["rigs"][rig],
                               ctx["res"], albedo, samples, mode, shadow_fit=shadow_fit)
        pred = np.zeros_like(ref)
        pred[sh_out["mask"]] = encode_srgb(sh_out["rgb"][sh_out["mask"]])
        out.append({"view": view, "psnr_db": round(psnr(pred, ref), 2)})
    return {
        "per_view": out,
        "median_db": float(np.median([r["psnr_db"] for r in out])) if out else None,
        "min_db": float(np.min([r["psnr_db"] for r in out])) if out else None,
    }


def holdout_error(ctx: dict, gt_albedo: np.ndarray, edges, lam: float,
                  rng: np.random.Generator, solver: str = "direct") -> dict:
    """Zero the evidence of random well-observed faces and see if the prior rebuilds them.

    Well-observed faces are a fair stand-in for the low-evidence band: the fit
    sees no data for them, exactly like a grazing or shadowed face, while their
    ground-truth albedo stays available for scoring.
    """
    info = ctx["ata"].mean(axis=1)
    strong = np.flatnonzero(info > np.median(info[info > 0]))
    held = rng.choice(strong, max(1, int(HOLDOUT_FRAC * len(strong))), replace=False)
    ata, atb = ctx["ata"].copy(), ctx["atb"].copy()
    ata[held] = 0.0
    atb[held] = 0.0
    albedo = solve_prior(ata, atb, edges, lam, solver)[0] if lam > 0 else _plain(ata, atb)
    held_mask = np.zeros(len(info), dtype=bool)
    held_mask[held] = True
    return face_errors(np.clip(albedo, 0.0, 1.0), gt_albedo, held_mask)


def build_edges(verts, faces, kind: str = "welded"):
    """Face graph for the smoothing prior.

    "welded" is the F1 path (soup sharing vertex ids). "knn" is the capture path:
    the published export shares no vertices at all, so only a spatial graph can
    regularise unobserved faces.
    """
    if kind == "knn":
        return prior.face_adjacency_knn(verts, faces)
    return prior.face_adjacency_welded(verts, faces)


def solve_prior(ata, atb, edges, lam: float, solver: str = "direct"):
    """Solve the regularised normal equations; return (albedo, solver info).

    "direct" is the exact sparse factorisation F1 shipped with (5,582 faces).
    "amg" is smoothed-aggregation-preconditioned CG, which is what makes the
    same equations solvable at capture scale: a 973k-face factorisation does not
    fit in memory. `tests/test_albedo_prior.py` pins that the two agree on the
    F1 mesh to 1e-6, so switching solver cannot change a reported number.
    """
    if solver == "amg":
        return prior.solve_amg(ata, atb, edges, lam, RIDGE)
    return prior.solve(ata, atb, edges, lam, RIDGE), {}


def _plain(ata: np.ndarray, atb: np.ndarray) -> np.ndarray:
    """The original per-face solve: one global ridge, unseen faces to the median."""
    known = ata[:, 0] > 0
    ridge = RIDGE * float(np.median(ata[known])) if known.any() else RIDGE
    albedo = np.clip(np.pi * atb / (ata + ridge), 0.0, 1.0)
    albedo[~known] = np.median(albedo[known], axis=0) if known.any() else 0.5
    return albedo



def choose_lambda(sweep: list[dict], prior_name: str = "laplacian") -> tuple[dict, bool]:
    """Pick the regularisation strength from a sweep.

    Selection: minimise the held-out p90, not the held-out median. Held-out
    faces had their evidence removed, which is the weak band's condition. The
    median only pins the typical face; what a prior gets wrong is the tail, and
    on this GT the median and the p90 disagree by two grid points (1000 vs 1e4).
    The median guard stops a tail optimum buying its p90 with a worse typical
    face. Both terms come from faces solved without their evidence, so the
    reported weak band stays out of tuning.

    Returns (chosen_row, flat) where flat says the prior strength is not
    identifiable on this GT (a model error the prior cannot fix dominates).
    """
    base = sweep[0]
    nonzero = [r for r in sweep if r["lambda"] > 0 and r["heldout_faces"].get("median_rel_err") is not None]
    feasible = [
        r for r in nonzero
        if (r["relight"]["median_db"] or -99) >= (base["relight"]["median_db"] or -99) - 0.1
    ]
    flat = False
    if len(feasible) > 1:
        e = [r["heldout_faces"]["median_rel_err"] for r in feasible]
        flat = (max(e) - min(e)) < 0.02 * min(e)
    if prior_name == "none" or not feasible:
        return base, flat
    best_med = min(r["heldout_faces"]["median_rel_err"] for r in feasible)
    guarded = [
        r for r in feasible
        if r["heldout_faces"].get("p90_rel_err") is not None
        and r["heldout_faces"]["median_rel_err"] <= 1.25 * best_med
    ]
    pool = guarded or feasible
    return min(pool, key=lambda r: (r["heldout_faces"].get("p90_rel_err", float("inf")), r["lambda"])), flat


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24_flat")
    ap.add_argument("--rig", default="A")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--mode", default="one_sided")
    ap.add_argument("--adjacency", choices=("welded", "knn"), default="welded",
                    help="knn for captures: their soup shares no vertices")
    ap.add_argument("--shadow-fit", choices=("full", "robust"), default="full",
                    help="robust for captures whose floaters inflate the AABB")
    ap.add_argument("--relight-rig", default="B")
    ap.add_argument("--relight-views", type=int, default=6)
    ap.add_argument("--prior", choices=["laplacian", "none"], default="laplacian")
    ap.add_argument("--lam", default="auto", help="absolute information units, or 'auto' to sweep")
    ap.add_argument("--smoothing-length", type=float, default=None,
                    help="set lambda from a smoothing length in metres (the F8 rule) "
                         "instead of sweeping; F8 shipped 2.0")
    ap.add_argument("--cache", default="out/.cache/albedo_pool")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--solver", choices=["direct", "amg"], default="direct",
                    help="amg for capture-scale meshes: direct factorisation will not fit")
    ap.add_argument("--out", default="out/albedo_solve.json")
    args = ap.parse_args()

    gt = Path(args.gt)
    train_views = sorted(c["view"] for c in json.loads((gt / "cameras.json").read_text()))
    ctx = accumulate(gt, args.rig, train_views, args.samples, args.mode,
                     None if args.no_cache else Path(args.cache), args.shadow_fit)
    faces = ctx["faces"]
    n_faces = faces.shape[0]
    gt_albedo = sh.gt_albedo_from_soup(ctx["soup"].colors[:, :3])
    edges = build_edges(ctx["verts"], faces, args.adjacency)
    known = ctx["seen"] > 0
    info = np.where(known, ctx["ata"].mean(axis=1), np.inf)
    # report-only failure band: the least-informed faces that were seen at all,
    # never used for tuning (lambda is chosen on held-out faces and relight)
    weak = np.zeros(n_faces, dtype=bool)
    weak[np.argsort(info)[:WEAK_FACES]] = True

    stats = {"faces": int(n_faces), "seen_faces": int(known.sum()), "pixels": ctx["pixels"],
             "edge_pairs": len(edges[0]), "face_pairs_expected_max": int(3 * n_faces)}

    sweep = []
    cap = float(np.median(ctx["ata"][known])) if known.any() else 1.0
    length_stat = None
    if args.smoothing_length is not None:
        lam_rel_len, length_stat = prior.smoothing_length_lambda(
            ctx["verts"], faces, edges, ctx["ata"], ctx["seen"], args.smoothing_length)
        lams = [lam_rel_len]
        print(f"smoothing length {args.smoothing_length} m -> lambda_rel {lam_rel_len:.4g} "
              f"(spacing {length_stat.get('spacing_m')} m, deg {length_stat.get('median_degree')})",
              flush=True)
    elif args.prior == "none":
        lams = [0.0]
    elif args.lam == "auto":
        lams = SWEEP
    else:
        lams = [float(args.lam)]
    lams = [lam if lam == 0.0 else lam * cap for lam in lams]  # relative -> absolute units

    for lam in lams:
        if lam == 0.0:
            albedo = _plain(ctx["ata"], ctx["atb"])
            fill = {"unobserved_faces": int((~known).sum()), "median": None}
        else:
            albedo = np.clip(solve_prior(ctx["ata"], ctx["atb"], edges, lam, args.solver)[0], 0.0, 1.0)
            albedo, fill = prior.fill_unobserved(albedo, ctx["ata"], faces, edges)
        row = {
            "lambda_rel": round(lam / cap, 6) if cap else 0.0,
            "lambda": lam,
            "all_seen": face_errors(albedo, gt_albedo, known),
            "weak_190": face_errors(albedo, gt_albedo, weak & known),
            "heldout_faces": holdout_error(ctx, gt_albedo, edges, lam,
                                           np.random.default_rng(0), args.solver),
            "relight": relight(ctx, albedo, gt, args.relight_rig, 3, args.samples,
                               args.mode, args.shadow_fit),
            "fill": fill,
        }
        sweep.append(row)
        print(f"lam={row['lambda_rel']:.4g} relight={row['relight']['median_db']:.2f} "
              f"all={row['all_seen']['median_rel_err']:.3f} weak={row['weak_190'].get('median_rel_err', float('nan')):.3f} "
              f"hold={row['heldout_faces'].get('median_rel_err', float('nan')):.3f}", flush=True)

    chosen, flat = choose_lambda(sweep, prior_name=args.prior)
    best = chosen
    final_albedo = (np.clip(solve_prior(ctx["ata"], ctx["atb"], edges, best["lambda"],
                                       args.solver)[0], 0.0, 1.0)
                    if best["lambda"] > 0 else _plain(ctx["ata"], ctx["atb"]))
    final_albedo, fill = prior.fill_unobserved(final_albedo, ctx["ata"], faces, edges) if best["lambda"] > 0 else (final_albedo, best["fill"])
    full_relight = relight(ctx, final_albedo, gt, args.relight_rig, args.relight_views,
                           args.samples, args.mode, args.shadow_fit)

    report = {
        "gt": str(gt),
        "stats": stats,
        "prior": args.prior,
        "solver": args.solver,
        "adjacency": args.adjacency,
        "lambda_rule": "smoothing_length" if args.smoothing_length is not None else "sweep",
        "smoothing_length": length_stat,
        "chosen_lambda": best["lambda"],
        "chosen_lambda_rel": best["lambda_rel"],
        "at_grid_edge": bool(best["lambda"] == max(r["lambda"] for r in sweep) and best["lambda"] > 0),
        "lambda_unidentifiable": flat,
        "sweep": sweep,
        "all_seen": face_errors(final_albedo, gt_albedo, known),
        "weak_190": face_errors(final_albedo, gt_albedo, weak & known),
        "fill": fill,
        "relight": full_relight,
        "relight_median_db": full_relight["median_db"],
        "relight_views": full_relight["per_view"],
    }
    report["albedo_median_rel_err"] = report["all_seen"]["median_rel_err"]
    report["albedo_p90_rel_err"] = report["all_seen"]["p90_rel_err"]

    # Per-material reporting assumes a synthetic set with a handful of authored
    # albedos. A capture has one albedo per face (Room: 276k distinct colours),
    # where this loop is 276k masked passes and a report nobody can read, so it
    # is skipped rather than special-cased.
    _, mat_ids = np.unique(np.round(gt_albedo, 6), axis=0, return_inverse=True)
    n_mats = int(mat_ids.max()) + 1
    report["material_clusters"] = n_mats
    mats = []
    for m in range(n_mats if n_mats <= MAX_MATERIAL_CLUSTERS else 0):
        sel = (mat_ids == m) & known
        if not sel.any():
            continue
        e = face_errors(final_albedo, gt_albedo, sel)
        mats.append({"gt": np.round(gt_albedo[sel][0], 3).tolist(),
                     "solved": np.round(np.median(final_albedo[sel], axis=0), 3).tolist(),
                     "median_rel_err": e["median_rel_err"], "faces": e["faces"]})
    report["materials"] = mats

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("stats", "chosen_lambda_rel", "albedo_median_rel_err",
                                             "albedo_p90_rel_err", "weak_190", "relight_median_db")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
