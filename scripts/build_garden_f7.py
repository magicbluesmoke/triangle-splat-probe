"""Build the F7 second-scene dataset: cameras + rigs for the Garden export.

F1-F6 all measured one synthetic room. The design doc's open question is
whether the pipeline *transfers* - whether the per-face albedo solve and the
graph prior behave on a different geometry class. The Garden is the adversarial
case, not a friendly one: 1,629,305 faces over 620,244 connected components
with 93% boundary edges, so a shared-edge Laplacian has almost no connectivity
to diffuse information across.

The protocol is the room's, unchanged, so the numbers are comparable:
`cameras.json` / `rigs.json` in the same shapes, two rigs (A trains, B is held
out), Cycles GT rendered from the soup with `blender/render_rigs.py`.

One assumption has to be stated because the Garden is a real capture: its
`colors` are treated as albedo, exactly as `gt24_flat` treats the synthetic
room's colours. F0 already showed a capture's colours are baked radiance, so
the albedo error reported here is "can the solve recover the colour the mesh
carries under this lighting", not "is this physically albedo". The relight
PSNR is the metric that does not depend on that assumption in the same way,
because rig B is never used in the fit.

Usage:
  python scripts/build_garden_f7.py            # write cameras.json + rigs.json
  python scripts/build_garden_f7.py --render   # ... and render the GT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_room_f2 import look_at  # same camera convention, one implementation

SRC = ROOT / "data/derived/garden_mild.npz"
DST = ROOT / "data/gt_f7_garden"

# Six cameras: three azimuths x two heights. Distance is 7.0 in a scene whose
# robust half-diagonal is 16.1, i.e. inside the capture rather than orbiting it;
# z is up, matching the export convention the Room rigs already use.
VIEWS = [(az, el, 7.0) for el in (12.0, 28.0) for az in (0.0, 120.0, 240.0)]


def robust_frame() -> tuple[np.ndarray, np.ndarray]:
    d = np.load(SRC)
    verts = d["verts"].astype(np.float64)
    lo, hi = np.percentile(verts, [2.0, 98.0], axis=0)
    return (lo + hi) / 2.0, hi - lo


def cameras(target: np.ndarray) -> list[dict]:
    out = []
    for i, (az, el, dist) in enumerate(VIEWS):
        a, e = math.radians(az), math.radians(el)
        loc = target + dist * np.array(
            [math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)]
        )
        out.append({
            "view": f"v{i:03d}",
            "location": np.round(loc, 6).tolist(),
            "rotation_euler": np.round(look_at(loc, target), 8).tolist(),
            "lens": 28.0,
        })
    return out


def rigs(target: np.ndarray) -> list[dict]:
    """Rig classes from F2, re-anchored to this scene's centre and scaled to it.

    A sun plus an area fill, B a different sun plus a point, so the relight
    number can be read beside the Room's. Energies are *not* the Room's: this
    scene's robust half-diagonal is 16.1 against the Room's 9.49, so the same
    wattage delivers about a quarter of the irradiance, and a fragmented scan
    self-shadows far more. The first render at Room energies left 58-92% of the
    frame below 0.02, which is a GT with no signal to fit; the scale below was
    set from the measured image statistics (mean 0.15-0.35, <40% near-black,
    <2% clipped), not from the solve.
    """
    t = np.asarray(target, dtype=np.float64)
    return [
        {"name": "A", "lights": [
            {"type": "SUN", "energy": 9.0, "rotation_deg": [52, 0, 35],
             "color": [1.0, 1.0, 1.0], "angle_deg": 6.0},
            {"type": "AREA", "energy": 900.0,
             "location": np.round(t + np.array([1.6, 1.2, 3.0]), 3).tolist(),
             "size": 1.5, "target": np.round(t, 3).tolist(),
             "color": [1.0, 0.96, 0.90]},
        ]},
        {"name": "B", "lights": [
            {"type": "SUN", "energy": 6.0, "rotation_deg": [28, 0, -130],
             "color": [1.0, 0.86, 0.68], "angle_deg": 2.0},
            {"type": "POINT", "energy": 450.0,
             "location": np.round(t + np.array([-2.0, -2.4, 1.6]), 3).tolist(),
             "radius": 0.25, "color": [1.0, 0.72, 0.45]},
        ]},
    ]


def camera_sanity(cams: list[dict]) -> list[dict]:
    """Distance from each camera to the nearest capture vertex, in metres.

    The Room rigs had a camera end up behind a wall, which produced trivial GT
    views. This is the cheap version of that check: a camera sitting inside
    geometry is within a face-width of a vertex, and the same vertex cloud is
    the whole scene.
    """
    verts = np.load(SRC)["verts"].astype(np.float64)
    tree = cKDTree(verts)
    out = []
    for cam in cams:
        dist, _ = tree.query(np.asarray(cam["location"], dtype=np.float64))
        out.append({"view": cam["view"], "nearest_vertex_m": round(float(dist), 3)})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--views", default=None, help="comma-separated subset for --render")
    ap.add_argument("--samples", type=int, default=16)
    args = ap.parse_args()

    target, span = robust_frame()
    half_diag = float(np.linalg.norm(span) / 2.0)
    cams = cameras(target)
    rig_list = rigs(target)
    DST.mkdir(parents=True, exist_ok=True)

    link = DST / "scene.npz"
    if not link.exists():
        os.symlink(SRC.resolve(), link)

    (DST / "cameras.json").write_text(json.dumps(cams, indent=2) + "\n")
    (DST / "rigs.json").write_text(json.dumps(rig_list, indent=2) + "\n")

    # Robust frame travels with the data: a later run must not re-derive a
    # different centre from a mesh that changed, or the camera ring silently
    # moves and the numbers become incomparable.
    (DST / "frame.json").write_text(json.dumps({
        "source": str(SRC.relative_to(ROOT)),
        "target": np.round(target, 4).tolist(),
        "robust_span": np.round(span, 4).tolist(),
        "robust_half_diagonal": round(half_diag, 4),
        "assumption": "capture colours are treated as per-face albedo, as in gt24_flat",
    }, indent=2) + "\n")

    print(f"centre {np.round(target, 3).tolist()}  span {np.round(span, 2).tolist()}  "
          f"half-diagonal {half_diag:.2f}")
    for row in camera_sanity(cams):
        flag = "  WARN inside geometry" if row["nearest_vertex_m"] < 0.3 else ""
        print(f"  {row['view']} nearest vertex {row['nearest_vertex_m']:7.3f} m{flag}")
    print(f"wrote {DST}/cameras.json ({len(cams)} views), rigs.json, frame.json")

    if not args.render:
        return 0
    blender = os.environ.get("BLENDER_BIN", str(Path.home() / ".local/share/blender/blender"))
    cmd = [blender, "--background", "--python", str(ROOT / "blender/render_rigs.py"), "--",
           "--npz", str(link), "--dir", str(DST), "--res", "640x480",
           "--samples", str(args.samples)]
    if args.views:
        cmd += ["--views", args.views]
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
