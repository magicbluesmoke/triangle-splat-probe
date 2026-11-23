"""Compare the Embree ray backend against the scanline rasteriser.

Two questions, both answered with measurements rather than a comment:

* **Equivalence** -- does the ray pass return the same face, depth and
  barycentrics as the scanline pass? Reported as coverage difference, face-id
  agreement over jointly covered pixels, and depth/barycentric error. Edge
  pixels can differ by one face where the sample sits exactly on a shared edge,
  so the script reports the count rather than asserting a bit-exact image.
* **Cost** -- how long does each pass take, per view and per mesh build.

Usage:
  python scripts/validate_rayraster.py                 # gt24_flat + gt24, 24 views each
  python scripts/validate_rayraster.py --room          # + one Room view (973k faces)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import tsp.rayraster as rr
from tsp.off_io import load_npz
from tsp.raster import rasterize


def load_cams(root: Path) -> list[dict]:
    data = json.loads((root / "cameras.json").read_text())
    return data if isinstance(data, list) else data["cameras"]


def compare(a: dict, b: dict) -> dict:
    cov_a = a["face_id"] >= 0
    cov_b = b["face_id"] >= 0
    both = cov_a & cov_b
    agree = (a["face_id"] == b["face_id"]) & both
    out = {
        "coverage_scanline": float(cov_a.mean()),
        "coverage_ray": float(cov_b.mean()),
        "face_id_agreement": float(agree.sum() / max(int(both.sum()), 1)),
        "disagree_px": int(both.sum() - agree.sum()),
        "coverage_delta_px": int(np.abs(cov_a.astype(int) - cov_b.astype(int)).sum()),
    }
    if agree.any():
        d = np.abs(a["depth"][agree] - b["depth"][agree])
        db = np.abs(a["bary"][:, agree] - b["bary"][:, agree]).max(axis=0)
        out["depth_max_abs"] = float(d.max())
        out["bary_max_abs"] = float(db.max())
    bad = both & ~agree
    if bad.any():
        # A sample landing exactly on a shared edge can resolve to either face;
        # that is the only kind of disagreement seen, so report its size rather
        # than folding it into the depth/bary statistics above.
        out["disagree_max_depth_gap"] = float(
            np.abs(a["depth"][bad] - b["depth"][bad]).max()
        )
    return out


def set_views(gt: Path, res: tuple[int, int], limit: int | None) -> dict:
    soup = load_npz(gt / "scene.npz")
    cams = load_cams(gt)
    if limit:
        cams = cams[:limit]
    rows = []
    t_scan = t_ray = 0.0
    t0 = time.perf_counter()
    rast = rr.RayRasteriser(soup.verts, soup.faces)
    t_build = time.perf_counter() - t0
    for i, cam in enumerate(cams):
        t0 = time.perf_counter()
        a = rasterize(soup.verts, soup.faces, cam, res)
        t_scan += time.perf_counter() - t0
        t0 = time.perf_counter()
        b = rast.rasterize(cam, res)
        t_ray += time.perf_counter() - t0
        rows.append({"view": i, **compare(a, b)})
    return {
        "gt": str(gt),
        "faces": int(soup.faces.shape[0]),
        "res": list(res),
        "views": rows,
        "summary": {
            "views": len(cams),
            "worst_face_id_agreement": min(r["face_id_agreement"] for r in rows),
            "max_disagree_px": max(r["disagree_px"] for r in rows),
            "max_depth_abs": max(r.get("depth_max_abs", 0.0) for r in rows),
            "max_bary_abs": max(r.get("bary_max_abs", 0.0) for r in rows),
            "scanline_s_per_view": t_scan / max(len(cams), 1),
            "ray_s_per_view": t_ray / max(len(cams), 1),
            "ray_build_s": t_build,
        },
    }


def room_view(res: tuple[int, int]) -> dict:
    soup = load_npz(Path("data/external/room.npz"))
    cam = {"location": [15.0, 2.0, 8.0], "rotation_euler": [1.2, 0.0, 1.1], "lens": 28.0}
    t0 = time.perf_counter()
    rast = rr.RayRasteriser(soup.verts, soup.faces)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = rast.rasterize(cam, res)
    t_ray = time.perf_counter() - t0
    t0 = time.perf_counter()
    a = rasterize(soup.verts, soup.faces, cam, res)
    t_scan = time.perf_counter() - t0
    return {
        "gt": "data/external/room.npz",
        "faces": int(soup.faces.shape[0]),
        "res": list(res),
        "views": [{"view": 0, **compare(a, b)}],
        "summary": {
            "views": 1,
            "scanline_s_per_view": t_scan,
            "ray_s_per_view": t_ray,
            "ray_build_s": t_build,
            "speedup": t_scan / max(t_ray + t_build, 1e-9),
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--room", action="store_true", help="also time one 973k-face Room view")
    ap.add_argument("--out", default="out/rayraster_validate.json")
    args = ap.parse_args(argv)
    res = tuple(int(v) for v in args.res.lower().split("x"))

    report = {"sets": []}
    for gt in ("data/gt24_flat", "data/gt24"):
        root = Path(gt)
        if not (root / "cameras.json").exists():
            continue
        report["sets"].append(set_views(root, res, args.limit))
    if args.room:
        report["room"] = room_view((res[0], res[1]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    for s in report["sets"]:
        m = s["summary"]
        print(
            f"{s['gt']}: {m['views']} views, worst face-id agreement "
            f"{m['worst_face_id_agreement']:.6f} ({m['max_disagree_px']} px), "
            f"depth max {m['max_depth_abs']:.3g}, bary max {m['max_bary_abs']:.3g} | "
            f"scanline {m['scanline_s_per_view']:.3f}s vs ray {m['ray_s_per_view']:.3f}s"
        )
    if "room" in report:
        m = report["room"]["summary"]
        print(
            f"Room {report['room']['faces']} faces: face-id agreement "
            f"{report['room']['views'][0]['face_id_agreement']:.6f} | "
            f"scanline {m['scanline_s_per_view']:.2f}s vs ray {m['ray_s_per_view']:.2f}s "
            f"(build {m['ray_build_s']:.2f}s, {m['speedup']:.1f}x)"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
