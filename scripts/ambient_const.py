"""Model-family test for the missing term on the F1 canonical GT.

Families, all fitted by weighted least squares per channel on a training split
of views and scored on the held-out split:

  const   E = S + c                 one additive constant irradiance per rig
  prop    E = (1+p) * S             one proportional gain per rig
  affine  E = s*S + c               gain + offset

The vertical stacking of per-view PSNR and the per-view deltas decide which
family is worth implementing in tsp.shade; the fit never sees the scored views.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from tsp.metrics import psnr
from tsp.off_io import load_npz
from tsp.raster import encode_srgb
from tsp.shade import gt_albedo_from_soup, shade_view

GT = Path("data/gt24_lambert")
CACHE = Path("out/ambient_pool.npz")


def srgb_to_linear(img: np.ndarray) -> np.ndarray:
    c = img.astype(np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def collect(rig: str, samples: int, mode: str):
    soup = load_npz(GT / "scene.npz")
    verts = soup.verts.astype(np.float64)
    faces = soup.faces.astype(np.int64)
    albedo = gt_albedo_from_soup(soup.colors[:, :3])
    cams = {c["view"]: c for c in json.loads((GT / "cameras.json").read_text())}
    rigs = {r["name"]: r for r in json.loads((GT / "rigs.json").read_text())}
    res = (640, 480)
    out = {}
    for view in sorted(cams):
        ref_srgb = np.asarray(Image.open(GT / "gt" / f"{view}_{rig}.png").convert("RGB")).astype(np.float64) / 255.0
        lin = srgb_to_linear(ref_srgb * 255.0)
        sh = shade_view(verts, faces, cams[view], rigs[rig], res, albedo, samples, mode=mode)
        m = sh["mask"]
        out[view] = {
            "L": lin[m],
            "S": sum(t["E"] for t in sh["terms"]),
            "V": np.mean([t["vis"] for t in sh["terms"] if "vis" in t], axis=0),
            "a": albedo[sh["face_id"][m]],
            "ref": ref_srgb,
            "mask": m,
            "pred_srgb": np.zeros_like(ref_srgb),
        }
        out[view]["pred_srgb"][m] = encode_srgb(sh["rgb"][m])
    return out


def fit(d: dict, views: list[str], family: str) -> np.ndarray:
    """Weighted LS for the family's parameters (RGB), pooled over views."""
    if family == "const":
        wsum = np.zeros(3)
        num = np.zeros(3)
        for v in views:
            x = d[v]
            w = (x["a"] / np.pi) ** 2
            target = np.pi * x["L"] / np.maximum(x["a"], 1e-6)
            wsum += w.sum(axis=0)
            num += (w * (target - x["S"])).sum(axis=0)
        return num / np.maximum(wsum, 1e-9)

    if family == "prop":
        num = np.zeros(3)
        den = np.zeros(3)
        for v in views:
            x = d[v]
            w = (x["a"] / np.pi) ** 2
            target = np.pi * x["L"] / np.maximum(x["a"], 1e-6)
            num += (w * x["S"] * (target - x["S"])).sum(axis=0)
            den += (w * x["S"] ** 2).sum(axis=0)
        return num / np.maximum(den, 1e-9)

    if family == "occl":
        num = np.zeros(3)
        den = np.zeros(3)
        for v in views:
            x = d[v]
            w = (x["a"] / np.pi) ** 2
            target = np.pi * x["L"] / np.maximum(x["a"], 1e-6)
            g = (1.0 - x["V"])[:, None]
            num += (w * g * (target - x["S"])).sum(axis=0)
            den += (w * g * g).sum(axis=0)
        return num / np.maximum(den, 1e-9)

    if family == "affine":
        # per channel 2x2 normal equations
        A = np.zeros((3, 2, 2))
        b = np.zeros((3, 2))
        for v in views:
            x = d[v]
            w = (x["a"] / np.pi) ** 2
            target = np.pi * x["L"] / np.maximum(x["a"], 1e-6)
            X = np.stack([x["S"], np.ones_like(x["S"])], axis=2)  # (N,3,2)
            for ch in range(3):
                wc = w[:, ch]
                A[ch] += np.einsum("n,ni,nj->ij", wc, X[:, ch], X[:, ch])
                b[ch] += np.einsum("n,ni->i", wc * target[:, ch], X[:, ch])
        out = np.zeros((3, 2))
        for ch in range(3):
            out[ch] = np.linalg.solve(A[ch], b[ch])
        return out  # [[s,c] per channel]
    raise ValueError(family)


def apply(x: dict, family: str, p: np.ndarray) -> np.ndarray:
    if family == "const":
        return x["S"] + p[None, :]
    if family == "prop":
        return x["S"] * (1.0 + p[None, :])
    if family == "occl":
        return x["S"] + p[None, :] * (1.0 - x["V"])[:, None]
    if family == "affine":
        return x["S"] * p[:, 0][None, :] + p[:, 1][None, :]
    raise ValueError(family)


def score(d: dict, views: list[str], family: str, p: np.ndarray) -> list[dict]:
    rows = []
    for v in views:
        x = d[v]
        pred = np.zeros_like(x["ref"])
        rgb = (x["a"] / np.pi) * apply(x, family, p)
        pred[x["mask"]] = encode_srgb(rgb)
        rows.append({
            "view": v,
            "psnr_db": round(psnr(pred, x["ref"]), 2),
            "lum_ratio": round(float(pred.mean() / max(x["ref"].mean(), 1e-6)), 3),
        })
    return rows


def main() -> int:
    report = {}
    pool = {}
    for rig in ("A", "B"):
        key = f"{rig}_s4_one_sided"
        if CACHE.exists():
            z = np.load(CACHE, allow_pickle=True)
            if key in z.files:
                pool[rig] = z[key].item()
                print("pool cache hit", rig, flush=True)
                continue
        pool[rig] = collect(rig, 4, "one_sided")
        np.savez(CACHE, **{k: np.array(v, dtype=object) for k, v in pool.items()})
        print("pool built", rig, flush=True)

    for rig in ("A", "B"):
        d = pool[rig]
        views = sorted(d)
        even, odd = views[::2], views[1::2]
        for family in ("const", "prop", "occl", "affine"):
            for tag, fit_views, test_views in (("even->odd", even, odd), ("odd->even", odd, even)):
                p = fit(d, fit_views, family)
                base = score(d, test_views, "const", np.zeros(3))
                got = score(d, test_views, family, p)
                report[f"{rig}_{family}_{tag}"] = {
                    "params": p.round(5).tolist(),
                    "base_median": round(float(np.median([r["psnr_db"] for r in base])), 2),
                    "fit_median": round(float(np.median([r["psnr_db"] for r in got])), 2),
                    "base_min": min(r["psnr_db"] for r in base),
                    "fit_min": min(r["psnr_db"] for r in got),
                    "per_view": [
                        {"view": b["view"], "base": b["psnr_db"], "fit": g["psnr_db"],
                         "d": round(g["psnr_db"] - b["psnr_db"], 2),
                         "lum_base": b["lum_ratio"], "lum_fit": g["lum_ratio"]}
                        for b, g in zip(base, got)
                    ],
                }
                print(rig, family, tag, "params", np.round(p, 4).tolist(), "median",
                      report[f"{rig}_{family}_{tag}"]["base_median"], "->",
                      report[f"{rig}_{family}_{tag}"]["fit_median"], flush=True)

    Path("out/ambient_families.json").write_text(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
