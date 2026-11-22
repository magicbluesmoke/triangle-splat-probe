"""Re-render the canonical GT views with a chosen bounce count.

The probe's premise is that the canonical GT is effectively direct-only. This
script tests it directly: rebuild the same soup scene and rig A, render at
max_bounces=0 (and optionally 2), and compare with data/gt24_flat/gt. A GT
that matches bounces=0 but not bounces=2 has no global illumination to recover.

Run:
  $BLENDER_BIN --background --python blender/check_direct_gt.py -- \
      --views v006,v014,v015,v020 --bounces 0 --out out/b0_check
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "blender"))
sys.path.insert(0, str(ROOT / "src"))

import build_synthetic as bs


def main() -> int:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", default="v006,v014,v015,v020")
    ap.add_argument("--bounces", default="0")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--specular", type=float, default=0.0)
    ap.add_argument("--sun-angle", type=float, default=None, help="override rig A sun angle in degrees")
    ap.add_argument("--roughness", type=float, default=None, help="override the soup material roughness")
    ap.add_argument("--area-size", type=float, default=None, help="override rig A area light size")
    ap.add_argument("--only", default="both", choices=["both", "sun", "area"],
                    help="render one light alone, to attribute a residual to a term")
    ap.add_argument("--out", default="out/b0_check")
    args = ap.parse_args(argv)

    views = [v.strip() for v in args.views.split(",") if v.strip()]
    bounces = [int(b) for b in args.bounces.split(",")]
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    cams = {c["view"]: c for c in json.loads((ROOT / "data/gt24_flat/cameras.json").read_text())}

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bs.SPECULAR_IOR = args.specular
    bs.build_from_soup(ROOT / "data/gt24_flat/scene.npz")
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    bpy.context.scene.world = world
    bs.rig_a()
    if args.sun_angle is not None:
        bpy.data.lights["sunA"].angle = math.radians(args.sun_angle)
    if args.roughness is not None:
        bsdf = bpy.data.materials["soup_shaded"].node_tree.nodes.get("Principled BSDF")
        bsdf.inputs["Roughness"].default_value = args.roughness
    if args.area_size is not None:
        bpy.data.lights["fillA"].size = args.area_size
    if args.only != "both":
        keep = {"sun": "sunA", "area": "fillA"}[args.only]
        for name in ("sunA", "fillA"):
            if name != keep:
                bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
    bs.setup_render((640, 480), args.samples)

    for view in views:
        cam = cams[view]
        c = bpy.data.cameras.new("C_" + view)
        obj = bpy.data.objects.new("C_" + view, c)
        bpy.context.collection.objects.link(obj)
        obj.location = cam["location"]
        obj.rotation_euler = cam["rotation_euler"]
        c.lens = cam["lens"]
        c.clip_end = 100.0
        bpy.context.scene.camera = obj
        for n in bounces:
            bpy.context.scene.cycles.max_bounces = n
            suffix = f"_A_{args.only}_b{n}" if args.only != "both" else f"_A_b{n}"
            bpy.context.scene.render.filepath = str(out / f"{view}{suffix}.png")
            bpy.ops.render.render(write_still=True)
            print(f"TSP_BOUNCE_CHECK {view} b{n}", flush=True)
        bpy.data.objects.remove(obj, do_unlink=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
