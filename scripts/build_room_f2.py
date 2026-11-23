"""Build the F2 capture-scale dataset: cameras + rigs for the Room export.

The capture is 973,048 faces of a real room; F2 asks whether the per-face
albedo model survives at that size. Two things are needed that F1's synthetic
set had baked in: a camera ring inside the room, and two light rigs (A trains,
B is held out). Cameras follow the same convention as `build_synthetic.py`
(azimuth/height/distance around a target, tracked to it) so the analytic
rasteriser reads them directly; rigs use AREA lights only, because a point
light's cube shadow map costs six passes per sample and a 973k-face mesh makes
that the dominant cost of the whole experiment.

Usage:
  python scripts/build_room_f2.py            # write cameras.json + rigs.json
  python scripts/build_room_f2.py --render   # ... and render the GT with Blender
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

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external"
DST = SRC / "room_f2"
TARGET = (0.35, 2.76, -2.06)  # robust 2-98th percentile centre, from the F0 report
RADIUS = 9.49

# Eight azimuths x two heights. Distance stays inside the room's ~19 unit span,
# so no camera sits behind a wall (the failure that produced 13 trivial GT views
# in F1's first synthetic layout).
VIEWS = [
    (az, el, 7.2)
    for el in (8.0, 24.0)
    for az in (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
]


def look_at(location, target) -> list[float]:
    """Rotation euler for a camera at `location` looking at `target` (-Z forward)."""
    loc = np.asarray(location, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    fwd = tgt - loc
    fwd /= np.linalg.norm(fwd)
    up_hint = np.array([0.0, 0.0, 1.0])
    if abs(float(fwd @ up_hint)) > 0.95:
        up_hint = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    R = np.stack([right, up, -fwd], axis=1)  # columns: x, y, z camera axes in world
    sy = float(np.clip(-R[2, 0], -1.0, 1.0))
    y = math.asin(sy)
    if abs(sy) < 0.999999:
        x = math.atan2(R[2, 1], R[2, 2])
        z = math.atan2(R[1, 0], R[0, 0])
    else:
        x = math.atan2(-R[1, 2], R[1, 1])
        z = 0.0
    return [x, y, z]


def cameras() -> list[dict]:
    out = []
    for i, (az, el, dist) in enumerate(VIEWS):
        a, e = math.radians(az), math.radians(el)
        loc = np.array(TARGET) + dist * np.array(
            [math.cos(e) * math.sin(a), -math.cos(e) * math.cos(a), math.sin(e)]
        )
        out.append(
            {
                "view": f"v{i:03d}",
                "location": np.round(loc, 6).tolist(),
                "rotation_euler": np.round(look_at(loc, TARGET), 8).tolist(),
                "lens": 28.0,
            }
        )
    return out


def rigs() -> list[dict]:
    """Two interior area-light rigs at capture scale.

    Energies are in watts for a ~19 unit room: `AREA 150` at 3 units is
    P/(pi*d^2) ~ 5 W/m^2, which lands mid-grey on these albedos. The F2 report
    records the measured luminance ratio, so a wrong scale shows up as a
    lum_ratio far from 1 rather than being hidden by PSNR.
    """
    return [
        {
            "name": "A",
            "lights": [
                {"type": "AREA", "energy": 150.0, "location": [1.6, 2.30, 1.2],
                 "size": 1.5, "target": [0.35, 0.60, -2.06], "color": [1.0, 0.96, 0.90]},
                {"type": "AREA", "energy": 60.0, "location": [-2.6, 2.00, -4.2],
                 "size": 2.0, "target": [0.35, 0.60, -1.20], "color": [0.88, 0.93, 1.0]},
            ],
        },
        {
            "name": "B",
            "lights": [
                {"type": "AREA", "energy": 180.0, "location": [-2.8, 2.20, 2.0],
                 "size": 1.2, "target": [0.35, 0.60, -2.06], "color": [1.0, 0.86, 0.70]},
                {"type": "AREA", "energy": 50.0, "location": [2.6, 1.60, -3.6],
                 "size": 2.4, "target": [0.00, 0.60, -1.60], "color": [0.82, 0.90, 1.0]},
            ],
        },
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", action="store_true")
    ap.add_argument("--views", default=None, help="comma-separated subset for --render")
    ap.add_argument("--samples", type=int, default=16)
    args = ap.parse_args()

    DST.mkdir(parents=True, exist_ok=True)
    src_npz = SRC / "room.npz"
    dst_npz = DST / "scene.npz"
    if not dst_npz.exists():
        os.symlink(src_npz.resolve(), dst_npz)
    (DST / "cameras.json").write_text(json.dumps(cameras(), indent=2) + "\n")
    (DST / "rigs.json").write_text(json.dumps(rigs(), indent=2) + "\n")
    print(f"wrote {DST}/cameras.json ({len(VIEWS)} views) and rigs.json")

    if args.render:
        blender = os.environ.get("BLENDER_BIN", str(Path.home() / ".local/share/blender/blender"))
        cmd = [
            blender, "--background", "--python", str(ROOT / "blender/render_rigs.py"), "--",
            "--npz", str(dst_npz), "--dir", str(DST), "--res", "640x480",
            "--samples", str(args.samples),
        ]
        if args.views:
            cmd += ["--views", args.views]
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    sys.exit(main())
