"""F5: what does the analytic shading model cost per frame at capture scale?

F1-F4 measured albedo accuracy. None of them measured the thing a game actually
needs: a frame budget. This times the existing model on the 973k-face room at
three resolutions and two light rigs, and splits the cost where the model allows
it (primary rays vs shadow rays), because the two scale differently.

Run: python scripts/f5_frametime.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tsp.shade as sh
from tsp import off_io

RES = [(640, 480), (1280, 720), (1920, 1080)]
SUN_RIG = {"name": "sun", "lights": [
    {"type": "SUN", "energy": 4.0, "rotation_deg": [52, 0, 35], "angle_deg": 3.0,
     "color": [1.0, 1.0, 1.0]},
]}
TWO_POINT = {"name": "two_point", "lights": [
    {"type": "POINT", "energy": 1200.0, "location": [0.35, 2.30, -2.06], "radius": 1.0,
     "color": [1.0, 0.97, 0.92]},
    {"type": "POINT", "energy": 400.0, "location": [3.2, 1.4, 1.4], "radius": 0.6,
     "color": [0.90, 0.94, 1.0]},
]}


def timed(fn, repeats: int = 1):
    best = float("inf")
    out = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return out, best


def main() -> int:
    scene = Path("data/external/room.npz")
    if not scene.exists():
        print(f"missing {scene}; cannot measure capture scale", file=sys.stderr)
        return 2
    soup = off_io.load_npz(scene)
    verts, faces = soup.verts, soup.faces
    albedo = sh.gt_albedo_from_soup(soup.colors[:, :3])
    cams = json.loads(Path("data/external/room_f2/cameras.json").read_text())
    cam = cams[0]

    # Warm up before timing: the first call pays BVH construction (~1 s on this
    # mesh) and would otherwise be charged to whichever row happens to be first.
    sh.RASTER_BACKEND = "embree"
    for rig in (SUN_RIG, TWO_POINT):
        sh.shade_view(verts, faces, cam, rig, (160, 120), albedo, n_samples=1, mode="one_sided")
    sh.rasterize(verts, faces, cam, (160, 120))

    rows = []
    print(f"room: {len(faces):,} faces, {len(verts):,} verts", flush=True)
    for backend in ("embree", "scanline"):
        sh.RASTER_BACKEND = backend
        for name, rig in (("sun", SUN_RIG), ("two_point", TWO_POINT)):
            for res in RES:
                if backend == "scanline" and res[0] > 640:
                    continue  # minutes per view; the 640x480 row sets the ratio
                _img, secs = timed(
                    lambda rig=rig, res=res: sh.shade_view(
                        verts, faces, cam, rig, res, albedo, n_samples=1, mode="one_sided"))
                rows.append({"backend": backend, "rig": name, "res": list(res),
                             "pixels": res[0] * res[1], "seconds": round(secs, 3),
                             "ms_per_frame": round(secs * 1000, 1),
                             "ms_per_megapixel": round(secs * 1000 / (res[0] * res[1] / 1e6), 1)})
                print(f"{backend:8s} {name:9s} {res[0]}x{res[1]}  {secs:7.3f} s  "
                      f"({secs * 1000 / (res[0] * res[1] / 1e6):8.1f} ms/Mpx)", flush=True)

    # How much of the frame is geometry and how much is shadow rays: rasterise at
    # each resolution with no lights at all.
    sh.RASTER_BACKEND = "embree"
    geom = []
    for res in RES:
        _img, secs = timed(lambda res=res: sh.rasterize(verts, faces, cam, res))
        geom.append({"res": list(res), "seconds": round(secs, 3)})
        print(f"geometry only {res[0]}x{res[1]}  {secs:7.3f} s", flush=True)

    out = {"scene": str(scene), "faces": len(faces), "samples": 1,
           "shade": rows, "geometry_only": geom}
    p = Path("out/f5_frametime.json")
    p.write_text(json.dumps(out, indent=2) + "\n")
    best = min((r for r in rows if r["backend"] == "embree" and r["rig"] == "sun"),
               key=lambda r: r["pixels"])
    print(f"\nbudget: {best['ms_per_frame']} ms/frame at {best['res'][0]}x{best['res'][1]} "
          f"for the sun rig -> {best['ms_per_frame'] / (1000 / 30):.1f}x a 30 fps budget")
    print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
