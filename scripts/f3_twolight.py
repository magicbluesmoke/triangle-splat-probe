"""F3: does a second lighting condition identify the albedo?

Runs the same fixed-topology solve F1/F2 use, but pools two rigs and compares
three ways of combining them against the authored albedo:

    rig A alone            what F1/F2 did (one condition)
    rig B alone            the other condition on its own
    A + B, scale known     both pools stacked, the model's units trusted
    A + B, scale unknown   one exposure per rig per channel, solved by alternation

The metric is the median relative error after the best single scale factor,
because that global factor is the part no number of conditions can identify: if
`a -> t*a` and every `s_k -> s_k/t` reproduce the same observations, the scale is
not in the data.

Run: python scripts/f3_twolight.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tsp.shade as sh
from tsp import albedo_prior as prior
from tsp import two_light as tl

_spec = importlib.util.spec_from_file_location("solve_albedo", ROOT / "scripts/solve_albedo.py")
solve_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(solve_mod)


def scaled_median_err(estimate: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    e, t = estimate[mask], truth[mask]
    g = float((e * t).sum() / max((e ** 2).sum(), 1e-12))
    return float(np.median(np.abs(g * e - t) / np.maximum(np.abs(t), 1e-9)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24_flat")
    ap.add_argument("--views", default="", help="comma list; default all")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--mode", default="one_sided")
    ap.add_argument("--lam", default="0,1000",
                    help="comma list of relative prior strengths to compare")
    ap.add_argument("--adjacency", choices=("welded", "knn"), default="welded",
                    help="welded for synthetic sets; knn for the capture exports, which share no vertices")
    ap.add_argument("--shadow-fit", choices=("full", "robust"), default="full",
                    help="full for synthetic sets; robust for the capture exports, whose AABB is 14x the room")
    ap.add_argument("--cache", default="out/.cache/albedo_pool")
    ap.add_argument("--joint-iters", type=int, default=40,
                    help="cap on the unknown-exposure alternation; it stops early on tol")
    ap.add_argument("--out", default="out/f3_twolight.json")
    args = ap.parse_args()

    root = Path(args.gt)
    cams = [c["view"] for c in json.loads((root / "cameras.json").read_text())]
    views = [v for v in (args.views.split(",") if args.views else cams) if v]
    out = {"gt": str(root), "views": len(views), "samples": args.samples,
           "mode": args.mode, "adjacency": args.adjacency,
           "shadow_fit": args.shadow_fit, "raster_backend": sh.RASTER_BACKEND}

    pools, timing = {}, {}
    for rig in ("A", "B"):
        t0 = time.perf_counter()
        ctx = solve_mod.accumulate(root, rig, views, args.samples, args.mode,
                                   Path(args.cache), args.shadow_fit)
        timing[rig] = round(time.perf_counter() - t0, 1)
        pools[rig] = {"ata": ctx["ata"], "atb": ctx["atb"]}
    edges = solve_mod.build_edges(ctx["verts"], ctx["faces"], args.adjacency)
    truth = sh.gt_albedo_from_soup(ctx["soup"].colors[:, :3])
    known = ctx["seen"] > 0
    cap = float(np.median(ctx["ata"][known]))

    def single(pool, lam):
        a, _info = prior.solve_amg(pool["ata"], pool["atb"], edges, lam, 1e-9)
        return np.clip(a, 0.0, 1.0)

    out["edge_pairs"] = len(edges[0])
    out["seen_faces"] = int(known.sum())
    out["by_lambda"] = {}
    for lam_rel in [float(x) for x in str(args.lam).split(",") if x.strip()]:
        lam = lam_rel * cap
        rows = {}
        for rig in ("A", "B"):
            rows[f"single_{rig}"] = scaled_median_err(single(pools[rig], lam), truth, known)
        for unknown in (False, True):
            res = tl.joint_solve([pools["A"], pools["B"]], edges, lam=lam,
                                 unknown_scale=unknown, solver="amg",
                                 iters=args.joint_iters)
            key = "joint_unknown_scale" if unknown else "joint_known_scale"
            rows[key] = scaled_median_err(res["albedo"], truth, known)
            rows[key + "_scales"] = res["scales"]
            rows[key + "_iters"] = res["iterations"]
            rows[key + "_converged"] = res["converged"]
            rows[key + "_history"] = res["history"]
        best = min(rows["single_A"], rows["single_B"])
        metrics = ("single_A", "single_B", "joint_known_scale", "joint_unknown_scale")
        out["by_lambda"][f"{lam_rel:g}"] = {
            "lambda_rel": lam_rel,
            "albedo_scaled_median_err": {k: rows[k] for k in metrics},
            "scales": {"known": rows["joint_known_scale_scales"],
                       "unknown": rows["joint_unknown_scale_scales"]},
            "iters": {"known": rows["joint_known_scale_iters"],
                      "unknown": rows["joint_unknown_scale_iters"]},
            "converged": {"known": rows["joint_known_scale_converged"],
                          "unknown": rows["joint_unknown_scale_converged"]},
            "history": rows["joint_unknown_scale_history"],
            "best_single": best,
            "joint_gain_vs_best_single": rows["joint_unknown_scale"] / best,
        }
    out["seconds"] = timing
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    for lam_rel, block in out["by_lambda"].items():
        print(f"lambda_rel {lam_rel}")
        for k, v in block["albedo_scaled_median_err"].items():
            print(f"  {k:24s} {v:.4f}")
        print(f"  gain vs best single: {block['joint_gain_vs_best_single']:.3f}")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
