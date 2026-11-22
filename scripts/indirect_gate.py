"""Gate the single-bounce indirect cache on the canonical Lambert GT.

Builds the per-face one-bounce cache for each rig, then scores every view with
and without it. The per-rig gain is fitted on one half of the views and scored on
the other half, so a gain cannot hide inside the views it is graded on. The raw
(k=1) physical cache is reported too; the gain exists because one bounce
underestimates multiple bounces and because the term is fitted against a GT that
has its own transport.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.indirect import rig_indirect
from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import gt_albedo_from_soup, shade_view

GT = Path("data/gt24_lambert")


def ref_srgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float64) / 255.0


def cache_for(rig: str, verts, faces, albedo, rigs, res, samples, rebuild: bool) -> np.ndarray:
    out = Path("out") / f"indirect_cache_{rig}.npy"
    if out.exists() and not rebuild:
        return np.load(out)
    E_dir, E_ind = rig_indirect(verts, faces, albedo, rigs[rig], res, samples)
    np.save(out, E_ind)
    np.save(Path("out") / f"direct_faces_{rig}.npy", E_dir)
    print(f"cache {rig}: E_dir mean {E_dir.mean(0).round(3)} E_ind mean {E_ind.mean(0).round(3)} "
          f"E_ind/E_dir {float(E_ind.sum() / max(E_dir.sum(), 1e-9)):.3f}", flush=True)
    return E_ind


def score(view: str, rig: str, cams, rigs, verts, faces, albedo, indirect, samples) -> dict:
    cam = cams[view]
    ref = ref_srgb(GT / "gt" / f"{view}_{rig}.png")
    rows = {}
    for label, ind in (("base", None), ("raw", indirect)):
        o = shade_view(verts, faces, cam, rigs[rig], (640, 480), albedo, samples,
                       mode="one_sided", indirect=ind)
        pred = np.zeros_like(ref)
        pred[o["mask"]] = encode_srgb(o["rgb"][o["mask"]])
        rows[label] = {"psnr": psnr(pred, ref), "lum": float(pred.mean() / max(ref.mean(), 1e-6)),
                       "S": sum(t["E"] for t in o["terms"] if t["light"] != "INDIRECT"),
                       "L": None, "a": albedo[o["face_id"][o["mask"]]],
                       "ind": None if ind is None else indirect[o["face_id"][o["mask"]]]}
    # one shade call is enough for the fit data; reuse base's mask via a second call only if raw asked
    lin = np.where(ref <= 0.04045, ref / 12.92, ((ref + 0.055) / 1.055) ** 2.4)
    rows["base"]["L"] = lin
    rows["base"]["mask"] = o["mask"]
    return rows


def gain(rows: dict, views: list[str]) -> np.ndarray:
    num = np.zeros(3)
    den = np.zeros(3)
    for v in views:
        x = rows[v]["base"]
        w = (x["a"] / np.pi) ** 2
        target = np.pi * x["L"][x["mask"]] / np.maximum(x["a"], 1e-6)
        xi = rows[v]["raw"]["ind"]
        num += (w * xi * (target - x["S"])).sum(0)
        den += (w * xi * xi).sum(0)
    return num / np.maximum(den, 1e-9)


def scaled_score(view, rig, cams, rigs, verts, faces, albedo, indirect, k, samples) -> float:
    ref = ref_srgb(GT / "gt" / f"{view}_{rig}.png")
    o = shade_view(verts, faces, cams[view], rigs[rig], (640, 480), albedo, samples,
                   mode="one_sided", indirect=indirect * k[None, :])
    pred = np.zeros_like(ref)
    pred[o["mask"]] = encode_srgb(o["rgb"][o["mask"]])
    return psnr(pred, ref)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--samples", type=int, default=4)
    args = ap.parse_args()

    soup = load_npz(GT / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cams = {c["view"]: c for c in json.loads((GT / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((GT / "rigs.json").read_text())}

    report = {}
    for rig in ("A", "B"):
        ind = cache_for(rig, verts, faces, albedo, rigs, (640, 480), args.samples, args.rebuild)
        rows = {v: score(v, rig, cams, rigs, verts, faces, albedo, ind, args.samples) for v in sorted(cams)}
        views = sorted(rows)
        even, odd = views[::2], views[1::2]
        entry = {"cache_mean": ind.mean(0).round(4).tolist(),
                 "cache_to_direct": round(float(ind.sum() / max(np.load(Path("out") / f"direct_faces_{rig}.npy").sum(), 1e-9)), 3)}
        for tag, fv, tv in (("even->odd", even, odd), ("odd->even", odd, even)):
            k = gain(rows, fv)
            base = [rows[v]["base"]["psnr"] for v in tv]
            raw = [rows[v]["raw"]["psnr"] for v in tv]
            scaled = [scaled_score(v, rig, cams, rigs, verts, faces, albedo, ind, k, args.samples) for v in tv]
            entry[tag] = {
                "k": k.round(4).tolist(),
                "median": {"base": round(float(np.median(base)), 2), "raw": round(float(np.median(raw)), 2),
                           "scaled": round(float(np.median(scaled)), 2)},
                "per_view": [
                    {"view": v, "base": round(b, 2), "raw": round(r, 2), "scaled": round(s, 2),
                     "d_raw": round(r - b, 2), "d_scaled": round(s - b, 2)}
                    for v, b, r, s in zip(tv, base, raw, scaled)
                ],
            }
            print(rig, tag, "k", k.round(3).tolist(), "median", entry[tag]["median"], flush=True)
            for row in entry[tag]["per_view"]:
                print("   ", row["view"], row["d_raw"], row["d_scaled"], flush=True)
        report[rig] = entry
    Path("out/indirect_gate.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
