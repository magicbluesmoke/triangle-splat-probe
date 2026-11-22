"""Render each rig light in isolation at one view, for unit calibration.

Without this, the sun/area/point gains are only identifiable up to their mutual
correlation, and a wrong light model hides inside the other light's scale.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_synthetic as bs

NPZ = Path("data/scene_src/scene.npz")
OUT = Path("out/calib")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bs.build_from_soup(NPZ)

    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.0
    bpy.context.scene.world = world

    cam = bs.add_camera(0.0, 8.0, 2.6)
    cam.data.clip_end = 100.0
    bs.setup_render((640, 480), 64)

    # Keep lights by name: bpy.data.objects is sorted alphabetically, so indexing
    # it by creation order silently swaps key/fill (it did: fillA came first).
    for rig_name, rig_fn, names in (
        ("A", bs.rig_a, {"key": "sunA", "fill": "fillA"}),
        ("B", bs.rig_b, {"key": "sunB", "fill": "lampB"}),
    ):
        for label, light_name in names.items():
            rig_fn()
            keep = bpy.data.objects[light_name]
            for ob in [o for o in bpy.data.objects if o.type == "LIGHT" and o is not keep]:
                bpy.data.objects.remove(ob, do_unlink=True)
            print(f"TSP_CALIB {rig_name} {label} {keep.name} {keep.data.type}", flush=True)
            bs.render_to(OUT / f"{rig_name}_{label}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
