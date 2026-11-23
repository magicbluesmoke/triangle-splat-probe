"""F4: can a second (or third) lighting condition catch a shading outlier?

F3 showed the second condition does not add information once the prior is in
place. The remaining argument for a second capture was robustness: a highlight
read as albedo, or a shadow the model calls lit, is per-condition, so pooling
should be able to outvote it. This measures that.

Outliers are injected in the *pool*, which is exact rather than an
approximation: if a face's observation is inflated by (1+h), then
``atb = sum E R -> (1+h) atb`` and ``atr2 = sum R^2 -> (1+h)^2 atr2``.

Run: python scripts/f4_outliers.py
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


def scaled_median_err(estimate, truth, mask):
    e, t = estimate[mask], truth[mask]
    g = float((e * t).sum() / max((e ** 2).sum(), 1e-12))
    return float(np.median(np.abs(g * e - t) / np.maximum(np.abs(t), 1e-9)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default="data/gt24_flat")
    ap.add_argument("--rigs", default="A,B,C")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--mode", default="one_sided")
    ap.add_argument("--lam", type=float, default=1000.0)
    ap.add_argument("--frac", type=float, default=0.05, help="fraction of faces corrupted")
    ap.add_argument("--height", type=float, default=1.0, help="outlier inflation (1.0 = 2x)")
    ap.add_argument("--rigs-file", default="rigs_three.json")
    ap.add_argument("--cache", default="out/.cache/albedo_pool")
    ap.add_argument("--out", default="out/f4_outliers.json")
    args = ap.parse_args()

    root = Path(args.gt)
    views = [c["view"] for c in json.loads((root / "cameras.json").read_text())]
    rigs = [r.strip() for r in args.rigs.split(",") if r.strip()]
    pools, timing = {}, {}
    for rig in rigs:
        t0 = time.perf_counter()
        ctx = solve_mod.accumulate(root, rig, views, args.samples, args.mode,
                                   Path(args.cache), "full", args.rigs_file)
        timing[rig] = round(time.perf_counter() - t0, 1)
        pools[rig] = {"ata": ctx["ata"], "atb": ctx["atb"], "atr2": ctx["atr2"]}
    edges = prior.face_adjacency_welded(ctx["verts"], ctx["faces"])
    truth = sh.gt_albedo_from_soup(ctx["soup"].colors[:, :3])
    seen = ctx["seen"] > 0
    cap = float(np.median(ctx["ata"][seen]))
    lam = args.lam * cap

    # corrupt the first condition only: the others still see the truth
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(seen)
    bad = rng.choice(idx, max(1, int(args.frac * idx.size)), replace=False)
    h = rng.uniform(0.5, args.height + 0.5, size=bad.size)[:, None]
    corrupt = {k: v.copy() for k, v in pools[rigs[0]].items()}
    corrupt["atb"][bad] *= 1.0 + h
    corrupt["atr2"][bad] *= (1.0 + h) ** 2

    def run(which, robust):
        plist = [corrupt if r == rigs[0] else pools[r] for r in which]
        res = tl.joint_solve(plist, edges, lam=lam, unknown_scale=False,
                             solver="amg", robust=robust)
        a = np.clip(res["albedo"], 0.0, 1.0)
        return {"all": scaled_median_err(a, truth, seen),
                "corrupted": scaled_median_err(a, truth, bad),
                "clean": scaled_median_err(a, truth, np.setdiff1d(idx, bad)),
                "weights": res["iterations"]}

    out = {"gt": str(root), "views": len(views), "samples": args.samples,
           "rigs": rigs, "lambda_rel": args.lam, "corrupted_faces": int(bad.size),
           "seen_faces": int(seen.sum()), "height": args.height, "results": {}}
    for which in (rigs[:2], rigs):
        key = f"k{len(which)}"
        out["results"][key] = {
            "rigs": which,
            "plain": run(which, False),
            "robust": run(which, True),
        }
        out["results"][key]["robust_gain"] = (
            out["results"][key]["robust"]["corrupted"] / out["results"][key]["plain"]["corrupted"]
        )
    out["seconds"] = timing
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2) + "\n")
    for k, blk in out["results"].items():
        print(f"{k} {blk['rigs']}: plain all {blk['plain']['all']:.4f} corrupt "
              f"{blk['plain']['corrupted']:.4f} | robust all {blk['robust']['all']:.4f} "
              f"corrupt {blk['robust']['corrupted']:.4f} | gain {blk['robust_gain']:.3f}")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
